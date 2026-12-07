import sys
from pathlib import Path

# Avoid shadowing Python's stdlib `inspect` module if run from the repo root.
_script_dir = str(Path(__file__).resolve().parent)
sys.path = [p for p in sys.path if p not in ("", _script_dir)]

import argparse
import json
from dataclasses import dataclass

import cv2
import numpy as np

MIN_VISIBLE_PIXELS = 200
LARGE_SURFACE_PIXELS = 100_000
PRESENT_THRESHOLD = 0.62
ABSENT_THRESHOLD = 0.48


@dataclass
class PartResult:
    stencil_value: int
    name: str
    status: str
    score: float
    edge_score: float
    crop_score: float
    visible_pixels: int
    note: str = ""


def load_bgr(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    return img


def extract_stencil_id_map(mask_img: np.ndarray) -> np.ndarray:
    """Extract a 2D integer stencil ID map from single-channel or 3-channel masks."""
    if mask_img.ndim == 2:
        return mask_img.copy()
    b, g, r = mask_img[:, :, 0], mask_img[:, :, 1], mask_img[:, :, 2]
    if np.array_equal(b, g) and np.array_equal(g, r):
        return r.copy()
    if int(b.max()) == 0 and int(g.max()) == 0:
        return r.copy()
    if int(g.max()) == 0 and int(r.max()) == 0:
        return b.copy()
    if int(b.max()) == 0 and int(r.max()) == 0:
        return g.copy()
    return r.copy()


def load_part_mapping(json_path: Path, mask_filename: str) -> list[dict]:
    data = json.loads(json_path.read_text(encoding="utf-8"))
    if mask_filename in data:
        return data[mask_filename]
    first_key = next(iter(data))
    return data[first_key]


def build_part_masks(
    id_map: np.ndarray,
    parts: list[dict],
    target_size: tuple[int, int],
) -> dict[int, np.ndarray]:
    """Build one binary uint8 mask (0/255) per part; resize with INTER_NEAREST only."""
    target_w, target_h = target_size
    if (id_map.shape[1], id_map.shape[0]) != (target_w, target_h):
        id_map = cv2.resize(id_map, (target_w, target_h), interpolation=cv2.INTER_NEAREST)

    masks: dict[int, np.ndarray] = {}
    for entry in parts:
        sv = int(entry["StencilValue"])
        binary = np.where(id_map == sv, 255, 0).astype(np.uint8)
        if (binary.shape[1], binary.shape[0]) != (target_w, target_h):
            binary = cv2.resize(binary, (target_w, target_h), interpolation=cv2.INTER_NEAREST)
        masks[sv] = binary
    return masks


def align_resize_only(
    real_bgr: np.ndarray,
    cad_bgr: np.ndarray,
    id_map: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, str]:
    h, w = real_bgr.shape[:2]
    if (cad_bgr.shape[1], cad_bgr.shape[0]) != (w, h):
        interp = cv2.INTER_AREA if (cad_bgr.shape[1] > w or cad_bgr.shape[0] > h) else cv2.INTER_LINEAR
        cad_aligned = cv2.resize(cad_bgr, (w, h), interpolation=interp)
    else:
        cad_aligned = cad_bgr

    if (id_map.shape[1], id_map.shape[0]) != (w, h):
        id_aligned = cv2.resize(id_map, (w, h), interpolation=cv2.INTER_NEAREST)
    else:
        id_aligned = id_map
    return cad_aligned, id_aligned, "resize (already aligned)"


def align_sift_ransac(
    real_bgr: np.ndarray,
    cad_bgr: np.ndarray,
    id_map: np.ndarray,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Align CAD and stencil mask to real photo using SIFT + RANSAC homography."""
    real_gray = cv2.cvtColor(real_bgr, cv2.COLOR_BGR2GRAY)
    cad_gray = cv2.cvtColor(cad_bgr, cv2.COLOR_BGR2GRAY)

    sift = cv2.SIFT_create(nfeatures=4000)
    fg_mask = (cad_gray > 5).astype(np.uint8) * 255
    kp_cad, des_cad = sift.detectAndCompute(cad_gray, fg_mask)
    kp_real, des_real = sift.detectAndCompute(real_gray, None)
    if des_cad is None or des_real is None or len(kp_cad) < 8 or len(kp_real) < 8:
        return None

    matcher = cv2.BFMatcher(cv2.NORM_L2)
    matches = matcher.knnMatch(des_cad, des_real, k=2)
    good = [m for pair in matches if len(pair) == 2 for m, n in [pair] if m.distance < 0.75 * n.distance]
    if len(good) < 12:
        return None

    src_pts = np.float32([kp_cad[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst_pts = np.float32([kp_real[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    homography, inlier_mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
    if homography is None or inlier_mask is None or int(inlier_mask.sum()) < 12:
        return None

    det = float(np.linalg.det(homography[:2, :2]))
    if not (0.05 < abs(det) < 20.0):
        return None

    h, w = real_bgr.shape[:2]
    cad_warped = cv2.warpPerspective(cad_bgr, homography, (w, h), flags=cv2.INTER_LINEAR)
    if (id_map.shape[1], id_map.shape[0]) != (cad_bgr.shape[1], cad_bgr.shape[0]):
        id_map = cv2.resize(id_map, (cad_bgr.shape[1], cad_bgr.shape[0]), interpolation=cv2.INTER_NEAREST)
    id_warped = cv2.warpPerspective(id_map, homography, (w, h), flags=cv2.INTER_NEAREST)
    return cad_warped, id_warped


def _collect_clicks(window_title: str, image: np.ndarray, min_points: int = 4) -> list[tuple[float, float]]:
    disp_scale = min(1.0, 1100.0 / max(image.shape[:2]))
    disp = cv2.resize(image, (0, 0), fx=disp_scale, fy=disp_scale, interpolation=cv2.INTER_AREA)
    points: list[tuple[float, float]] = []

    def on_mouse(event: int, x: int, y: int, _flags: int, _param: object) -> None:
        if event == cv2.EVENT_LBUTTONDOWN:
            points.append((x / disp_scale, y / disp_scale))

    cv2.namedWindow(window_title, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(window_title, on_mouse)

    while True:
        canvas = disp.copy()
        for idx, (px, py) in enumerate(points, start=1):
            dx, dy = int(round(px * disp_scale)), int(round(py * disp_scale))
            cv2.circle(canvas, (dx, dy), 6, (0, 255, 0), -1)
            cv2.putText(canvas, str(idx), (dx + 8, dy - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        msg = f"Click >= {min_points} pts ({len(points)} selected). Enter=Done, Z=Undo, Esc=Abort"
        cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 34), (0, 0, 0), -1)
        cv2.putText(canvas, msg, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.imshow(window_title, canvas)
        key = cv2.waitKey(30) & 0xFF
        if key in (13, 10) and len(points) >= min_points:
            break
        if key in (ord("z"), ord("Z")) and points:
            points.pop()
        if key == 27:
            points.clear()
            break

    cv2.destroyWindow(window_title)
    return points


def align_manual_points(
    real_bgr: np.ndarray,
    cad_bgr: np.ndarray,
    id_map: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Interactive fallback: user clicks 4+ corresponding points on CAD then Real."""
    cad_pts = _collect_clicks("Step 1: Click 4+ points on CAD", cad_bgr, min_points=4)
    if len(cad_pts) < 4:
        raise RuntimeError("Manual alignment aborted before selecting 4 CAD points.")
    real_pts = _collect_clicks("Step 2: Click corresponding points on Real", real_bgr, min_points=len(cad_pts))
    if len(real_pts) != len(cad_pts):
        raise RuntimeError("Point count mismatch between CAD and Real selections.")

    homography, _ = cv2.findHomography(
        np.float32(cad_pts).reshape(-1, 1, 2),
        np.float32(real_pts).reshape(-1, 1, 2),
        cv2.RANSAC,
        5.0,
    )
    if homography is None:
        raise RuntimeError("Failed to compute homography from manually clicked points.")

    h, w = real_bgr.shape[:2]
    cad_warped = cv2.warpPerspective(cad_bgr, homography, (w, h), flags=cv2.INTER_LINEAR)
    if (id_map.shape[1], id_map.shape[0]) != (cad_bgr.shape[1], cad_bgr.shape[0]):
        id_map = cv2.resize(id_map, (cad_bgr.shape[1], cad_bgr.shape[0]), interpolation=cv2.INTER_NEAREST)
    id_warped = cv2.warpPerspective(id_map, homography, (w, h), flags=cv2.INTER_NEAREST)
    return cad_warped, id_warped


def align_cad_to_real(
    real_bgr: np.ndarray,
    cad_bgr: np.ndarray,
    id_map: np.ndarray,
    align_mode: str,
) -> tuple[np.ndarray, np.ndarray, str]:
    if align_mode == "resize":
        return align_resize_only(real_bgr, cad_bgr, id_map)
    if align_mode == "manual":
        cad_w, id_w = align_manual_points(real_bgr, cad_bgr, id_map)
        return cad_w, id_w, "manual 4+ point homography"

    # SIFT + RANSAC homography with manual 4+ point fallback
    res = align_sift_ransac(real_bgr, cad_bgr, id_map)
    if res is not None:
        return res[0], res[1], "SIFT + RANSAC homography"
    cad_w, id_w = align_manual_points(real_bgr, cad_bgr, id_map)
    return cad_w, id_w, "manual 4+ point fallback"


def prepare_image_features(bgr: np.ndarray) -> dict[str, np.ndarray]:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    eq = clahe.apply(blurred)

    gx_eq = cv2.Sobel(eq, cv2.CV_32F, 1, 0, ksize=3)
    gy_eq = cv2.Sobel(eq, cv2.CV_32F, 0, 1, ksize=3)
    mag_eq = np.hypot(gx_eq, gy_eq)

    gx_raw = cv2.Sobel(blurred, cv2.CV_32F, 1, 0, ksize=3)
    gy_raw = cv2.Sobel(blurred, cv2.CV_32F, 0, 1, ksize=3)
    mag_raw = np.hypot(gx_raw, gy_raw)

    edges = cv2.Canny(eq, 35, 110)
    edges_d5 = cv2.dilate(edges, np.ones((5, 5), np.uint8))
    edges_d9 = cv2.dilate(edges, np.ones((9, 9), np.uint8))

    return {
        "gx": gx_eq,
        "gy": gy_eq,
        "mag": mag_eq,
        "mag_raw": mag_raw,
        "edges": edges,
        "edges_d5": edges_d5,
        "edges_d9": edges_d9,
    }


def score_part(
    part_mask: np.ndarray,
    real_feat: dict[str, np.ndarray],
    cad_feat: dict[str, np.ndarray],
    stencil_value: int,
    name: str,
) -> tuple[PartResult, np.ndarray]:
    """Compute outline edge match + real-vs-CAD crop score for a single part."""
    # Morphological opening strips 1-px anti-aliased boundary bleed from occluded parts.
    opened = cv2.morphologyEx((part_mask > 0).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    visible_pixels = int(opened.sum())

    if visible_pixels < MIN_VISIBLE_PIXELS:
        return (
            PartResult(
                stencil_value=stencil_value,
                name=name,
                status="uncertain",
                score=0.0,
                edge_score=0.0,
                crop_score=0.0,
                visible_pixels=visible_pixels,
                note="occluded / not visible in view",
            ),
            opened,
        )

    h, w = opened.shape
    ys, xs = np.where(opened > 0)
    pad = 8
    y0, y1 = max(0, int(ys.min()) - pad), min(h, int(ys.max()) + pad + 1)
    x0, x1 = max(0, int(xs.min()) - pad), min(w, int(xs.max()) + pad + 1)

    pc = opened[y0:y1, x0:x1]
    m_in = pc > 0
    m_dil = cv2.dilate(pc, np.ones((7, 7), np.uint8)) > 0
    outline = (cv2.dilate(pc, np.ones((5, 5), np.uint8)) - cv2.erode(pc, np.ones((5, 5), np.uint8))) > 0

    real_edge_map = (
        real_feat["edges_d9"][y0:y1, x0:x1]
        if visible_pixels >= LARGE_SURFACE_PIXELS
        else real_feat["edges_d5"][y0:y1, x0:x1]
    )
    edge_hit = float(real_edge_map[outline].mean() / 255.0) if outline.any() else 0.0

    cad_e_in = (cad_feat["edges"][y0:y1, x0:x1] > 0) & m_dil
    cad_edge_recall = float((real_edge_map[cad_e_in] > 0).mean()) if cad_e_in.any() else edge_hit
    edge_score = 0.5 * min(edge_hit / 0.42, 1.0) + 0.5 * min(cad_edge_recall / 0.42, 1.0)

    mf = cad_feat["mag"][y0:y1, x0:x1][m_dil]
    mb = real_feat["mag"][y0:y1, x0:x1][m_dil]
    denom = float(np.linalg.norm(mf) * np.linalg.norm(mb)) + 1e-6
    g_cos = float(np.dot(mf, mb) / denom)

    gxf = cad_feat["gx"][y0:y1, x0:x1][m_dil]
    gyf = cad_feat["gy"][y0:y1, x0:x1][m_dil]
    gxb = real_feat["gx"][y0:y1, x0:x1][m_dil]
    gyb = real_feat["gy"][y0:y1, x0:x1][m_dil]
    orient_sim = float(np.abs(gxf * gxb + gyf * gyb).sum() / denom)

    rmb = float(real_feat["mag_raw"][y0:y1, x0:x1][m_in].mean())
    rmf = float(cad_feat["mag_raw"][y0:y1, x0:x1][m_in].mean())
    energy_ret = float(np.clip(rmb / max(rmf, 2.5), 0.0, 1.0))

    g_norm = float(np.clip((g_cos - 0.12) / 0.22, 0.0, 1.0))
    o_norm = float(np.clip((orient_sim - 0.09) / 0.18, 0.0, 1.0))
    struct_score = 0.45 * g_norm + 0.35 * o_norm + 0.20 * energy_ret

    if visible_pixels >= LARGE_SURFACE_PIXELS:
        crop_score = struct_score
        total_score = 0.50 * edge_score + 0.50 * crop_score
    else:
        ero5 = cv2.erode(pc, np.ones((5, 5), np.uint8)) > 0
        non_flat = float((real_feat["mag_raw"][y0:y1, x0:x1][ero5] >= 1.5).mean()) if ero5.any() else 1.0
        tex_gate = float(np.clip((non_flat - 0.15) / 0.50, 0.0, 1.0))
        crop_score = struct_score * (0.20 + 0.80 * tex_gate)
        total_score = (0.30 * edge_score + 0.70 * crop_score) * (0.50 + 0.50 * tex_gate)

    if total_score >= PRESENT_THRESHOLD:
        status = "present"
    elif total_score >= ABSENT_THRESHOLD:
        status = "uncertain"
    else:
        status = "absent"

    return (
        PartResult(
            stencil_value=stencil_value,
            name=name,
            status=status,
            score=total_score,
            edge_score=edge_score,
            crop_score=crop_score,
            visible_pixels=visible_pixels,
        ),
        opened,
    )


def _place_non_overlapping_labels(
    canvas: np.ndarray,
    items: list[tuple[str, int, int]],
    box_color: tuple[int, int, int],
) -> None:
    h, w = canvas.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = max(0.5, min(0.85, w / 4200.0))
    thickness = 2 if scale >= 0.7 else 1

    # Sort top-to-bottom so vertical collision avoidance stays deterministic.
    placed_boxes: list[tuple[int, int, int, int]] = []
    for text, cx, cy in sorted(items, key=lambda t: (t[2], t[1])):
        (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)
        bw, bh = tw + 12, th + baseline + 10
        tx = int(np.clip(cx - bw // 2, 10, max(10, w - bw - 10)))
        ty = int(np.clip(cy - bh // 2, 90, max(90, h - bh - 10)))

        # Nudge downward or upward to avoid covering earlier labels.
        step = bh + 6
        for attempt in range(12):
            cand_y = ty + ((attempt + 1) // 2) * step * (1 if attempt % 2 == 1 else -1)
            cand_y = int(np.clip(cand_y, 90, max(90, h - bh - 10)))
            x1, y1, x2, y2 = tx, cand_y, tx + bw, cand_y + bh
            overlaps = any(not (x2 <= px1 or x1 >= px2 or y2 <= py1 or y1 >= py2) for px1, py1, px2, py2 in placed_boxes)
            if not overlaps:
                ty = cand_y
                break

        x1, y1, x2, y2 = tx, ty, tx + bw, ty + bh
        placed_boxes.append((x1, y1, x2, y2))

        lx, ly = (x1 + x2) // 2, (y1 + y2) // 2
        if abs(lx - cx) > 10 or abs(ly - cy) > 10:
            cv2.line(canvas, (cx, cy), (lx, ly), box_color, 2, cv2.LINE_AA)
            cv2.circle(canvas, (cx, cy), 5, box_color, -1)

        cv2.rectangle(canvas, (x1, y1), (x2, y2), (20, 20, 20), -1)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), box_color, 2)
        cv2.putText(canvas, text, (x1 + 6, y2 - baseline - 4), font, scale, (255, 255, 255), thickness, cv2.LINE_AA)


def render_overlay(
    base_bgr: np.ndarray,
    results: list[PartResult],
    cleaned_masks: dict[int, np.ndarray],
    target_status: str,
    color_bgr: tuple[int, int, int],
    image_label: str,
    title: str,
) -> np.ndarray:
    canvas = base_bgr.copy()
    matched = [r for r in results if r.status == target_status]

    # Paint large background structures first with lighter fill so small parts remain clear.
    matched_sorted = sorted(matched, key=lambda r: r.visible_pixels, reverse=True)
    label_items: list[tuple[str, int, int]] = []

    for r in matched_sorted:
        m = cleaned_masks[r.stencil_value] > 0
        if not m.any():
            continue
        alpha = 0.22 if r.visible_pixels >= LARGE_SURFACE_PIXELS else 0.42
        overlay = canvas.copy()
        overlay[m] = color_bgr
        canvas = cv2.addWeighted(overlay, alpha, canvas, 1.0 - alpha, 0.0)

        contours, _ = cv2.findContours(cleaned_masks[r.stencil_value], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(canvas, contours, -1, color_bgr, 3)

        ys, xs = np.where(m)
        cx, cy = int(xs.mean()), int(ys.mean())
        label_items.append((f"{r.name} ({r.score:.2f})", cx, cy))

    _place_non_overlapping_labels(canvas, label_items, color_bgr)

    # Legend banner at top-left
    present_n = sum(1 for r in results if r.status == "present")
    absent_n = sum(1 for r in results if r.status == "absent")
    uncertain_n = sum(1 for r in results if r.status == "uncertain")

    h, w = canvas.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = max(0.55, min(0.9, w / 3600.0))
    thick = 2 if scale >= 0.7 else 1

    panel_w = min(w - 20, int(1050 * (scale / 0.8)))
    panel_h = int(110 * (scale / 0.8))
    panel = canvas[10 : 10 + panel_h, 10 : 10 + panel_w].copy()
    cv2.rectangle(canvas, (10, 10), (10 + panel_w, 10 + panel_h), (15, 15, 15), -1)
    canvas[10 : 10 + panel_h, 10 : 10 + panel_w] = cv2.addWeighted(
        canvas[10 : 10 + panel_h, 10 : 10 + panel_w], 0.82, panel, 0.18, 0.0
    )
    cv2.rectangle(canvas, (10, 10), (10 + panel_w, 10 + panel_h), (220, 220, 220), 2)

    cv2.putText(canvas, f"{title} | {image_label}", (24, int(10 + 34 * (scale / 0.8))), font, scale, (255, 255, 255), thick, cv2.LINE_AA)

    swatch_y = int(10 + 52 * (scale / 0.8))
    swatch_s = int(20 * (scale / 0.8))
    cv2.rectangle(canvas, (24, swatch_y), (24 + swatch_s, swatch_y + swatch_s), color_bgr, -1)
    status_line = f"{target_status.upper()} ({len(matched)})   |   Total: Present={present_n}, Absent={absent_n}, Uncertain={uncertain_n}"
    if not matched:
        status_line = f"None {target_status}   |   Total: Present={present_n}, Absent={absent_n}, Uncertain={uncertain_n}"
    cv2.putText(
        canvas,
        status_line,
        (24 + swatch_s + 12, swatch_y + swatch_s - 2),
        font,
        scale * 0.88,
        (235, 235, 235),
        thick,
        cv2.LINE_AA,
    )
    return canvas


def print_results_table(image_name: str, align_desc: str, results: list[PartResult]) -> None:
    print("\n" + "=" * 92)
    print(f"RESULTS FOR: {image_name}  [alignment: {align_desc}]")
    print("=" * 92)
    print(f"{'ID':>3}  {'Part':<40}  {'Status':<10}  {'Score':>6}  {'Edge':>6}  {'Crop':>6}  {'Pixels':>8}  Note")
    print("-" * 92)
    for r in results:
        print(
            f"{r.stencil_value:>3}  {r.name:<40}  {r.status:<10}  "
            f"{r.score:>6.3f}  {r.edge_score:>6.3f}  {r.crop_score:>6.3f}  {r.visible_pixels:>8d}  {r.note}"
        )


def process_folder(
    folder: Path,
    real_image_args: list[str] | None,
    align_mode: str,
) -> None:
    cad_path = folder / "FG_00.png"
    mask_path = folder / "Mask_00_00.bmp"
    json_path = folder / "0000.json"

    cad_bgr_raw = load_bgr(cad_path)
    mask_raw = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
    if mask_raw is None:
        raise FileNotFoundError(f"Could not read mask: {mask_path}")
    id_map_raw = extract_stencil_id_map(mask_raw)
    parts_meta = load_part_mapping(json_path, mask_path.name)

    if real_image_args:
        real_paths = [Path(p) if Path(p).is_absolute() else (folder / p) for p in real_image_args]
    else:
        candidates = [folder / "BG_00.png"] + sorted(
            p for p in folder.iterdir()
            if p.is_file() and p.name.startswith("BG_00_TestImage") and p.suffix.lower() == ".png"
        )
        real_paths = [p for p in candidates if p.exists()]

    results_root = folder / "results"
    results_root.mkdir(parents=True, exist_ok=True)

    for real_path in real_paths:
        real_bgr = load_bgr(real_path)

        # Check whether align_check.png confirms CAD & real share alignment; otherwise align via SIFT/manual.
        effective_mode = align_mode
        if align_mode == "auto":
            if (folder / "align_check.png").exists() and real_bgr.shape[:2] == cad_bgr_raw.shape[:2]:
                effective_mode = "resize"
            else:
                effective_mode = "sift"

        cad_bgr, id_map, align_desc = align_cad_to_real(real_bgr, cad_bgr_raw, id_map_raw, effective_mode)
        part_masks = build_part_masks(id_map, parts_meta, (real_bgr.shape[1], real_bgr.shape[0]))

        real_feat = prepare_image_features(real_bgr)
        cad_feat = prepare_image_features(cad_bgr)

        results: list[PartResult] = []
        cleaned_masks: dict[int, np.ndarray] = {}
        for entry in parts_meta:
            sv = int(entry["StencilValue"])
            name = str(entry["Name"])
            res, cleaned = score_part(part_masks[sv], real_feat, cad_feat, sv, name)
            results.append(res)
            cleaned_masks[sv] = cleaned * 255

        print_results_table(f"{folder.name}/{real_path.name}", align_desc, results)

        out_dir = results_root / real_path.stem
        out_dir.mkdir(parents=True, exist_ok=True)

        present_real = render_overlay(
            real_bgr, results, cleaned_masks, "present", (0, 210, 0), real_path.name, "Present Parts (Real)"
        )
        present_cad = render_overlay(
            cad_bgr, results, cleaned_masks, "present", (0, 210, 0), real_path.name, "Present Parts (CAD)"
        )
        absent_real = render_overlay(
            real_bgr, results, cleaned_masks, "absent", (0, 0, 230), real_path.name, "Absent Parts (Real)"
        )

        cv2.imwrite(str(out_dir / "present_real.png"), present_real)
        cv2.imwrite(str(out_dir / "present_cad.png"), present_cad)
        cv2.imwrite(str(out_dir / "absent_real.png"), absent_real)
        print(f"Saved overlays -> {out_dir}")


def main() -> None:
    default_root = Path(__file__).resolve().parent / "AI_sample_CAD"
    parser = argparse.ArgumentParser(description="Verify CAD parts against real photos.")
    parser.add_argument(
        "--folders",
        nargs="+",
        type=Path,
        default=[default_root, default_root / "TestCase2"],
        help="Dataset folders to process.",
    )
    parser.add_argument(
        "--images",
        nargs="+",
        default=None,
        help="Optional list of real image filenames or paths (only valid when passing a single folder).",
    )
    parser.add_argument(
        "--align",
        choices=["auto", "resize", "sift", "manual"],
        default="auto",
        help="Alignment mode: 'auto' uses resize if align_check.png exists and sizes match, else SIFT+RANSAC with manual click fallback.",
    )
    args = parser.parse_args()

    if args.images and len(args.folders) > 1:
        raise ValueError("--images can only be specified with a single folder.")

    for folder in args.folders:
        process_folder(folder, args.images, args.align)


if __name__ == "__main__":
    main()
