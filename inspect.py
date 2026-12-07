import argparse
import json
import sys
from pathlib import Path

# Avoid shadowing Python's stdlib `inspect` module (used by numpy) when run as `python inspect.py`.
_script_dir = str(Path(__file__).resolve().parent)
sys.path = [p for p in sys.path if p not in ("", _script_dir)]

import cv2
import numpy as np

OUTPUT_FILENAMES = {"align_check.png", "contact_sheet.png"}
IMAGE_EXTENSIONS = {".png", ".bmp", ".jpg", ".jpeg", ".tif", ".tiff"}


def load_image_unchanged(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise RuntimeError(f"Failed to read image: {path}")
    return img


def to_bgr(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    return img


def inspect_images(folder: Path) -> dict[str, np.ndarray]:
    print("\n--- 1. Image Shapes and Dtypes ---")
    images: dict[str, np.ndarray] = {}
    files = sorted(
        p for p in folder.iterdir()
        if p.is_file()
        and p.suffix.lower() in IMAGE_EXTENSIONS
        and p.name not in OUTPUT_FILENAMES
    )
    for path in files:
        img = load_image_unchanged(path)
        images[path.name] = img
        extra = ""
        if img.ndim == 3 and img.shape[2] == 4:
            alpha = img[:, :, 3]
            extra = f" (alpha min={int(alpha.min())}, max={int(alpha.max())})"
        print(f"  {path.name}: shape={img.shape}, dtype={img.dtype}{extra}")
    return images


def inspect_mask(mask_path: Path, mask: np.ndarray) -> set:
    print(f"\n--- 2. Unique Pixel Values in {mask_path.name} ---")
    total_pixels = mask.shape[0] * mask.shape[1]

    if mask.ndim == 2:
        vals, counts = np.unique(mask, return_counts=True)
        print(f"  Single-channel mask: {len(vals)} unique values (total pixels={total_pixels})")
        for v, c in zip(vals, counts):
            pct = 100.0 * c / total_pixels
            print(f"    value={int(v):>3}: count={int(c):>10} ({pct:6.2f}%)")
        return {int(v) for v in vals}

    flat = mask.reshape(-1, mask.shape[2])
    colors, counts = np.unique(flat, axis=0, return_counts=True)
    channels_equal = bool(
        np.all(mask[:, :, 0] == mask[:, :, 1]) and np.all(mask[:, :, 1] == mask[:, :, 2])
    )
    print(
        f"  {mask.shape[2]}-channel mask: {len(colors)} unique colors "
        f"(total pixels={total_pixels}, B==G==R everywhere: {channels_equal})"
    )
    max_to_print = 200
    for idx, (col, c) in enumerate(zip(colors, counts)):
        if idx >= max_to_print:
            print(f"    ... ({len(colors) - max_to_print} more unique colors omitted)")
            break
        pct = 100.0 * c / total_pixels
        col_tuple = tuple(int(x) for x in col)
        print(f"    color={col_tuple}: count={int(c):>10} ({pct:6.2f}%)")

    if channels_equal:
        return {int(col[0]) for col in colors}
    return {tuple(int(x) for x in col) for col in colors}


def inspect_json(json_path: Path, mask_values: set, mask_ndim: int, channels_equal: bool) -> None:
    print(f"\n--- 3. Contents of {json_path.name} & Mask Verification ---")
    raw_text = json_path.read_text(encoding="utf-8")
    print(raw_text)
    data = json.loads(raw_text)

    if not isinstance(data, dict):
        print("  WARNING: Expected top-level JSON object.")
        return

    # Determine which channel carries StencilValue when mask is 3-channel with unequal channels
    active_channel_idx = None
    active_channel_name = None
    if mask_ndim >= 3 and not channels_equal:
        # Check if values live purely in one BGR channel (e.g. (0, 0, v) -> Red channel idx 2)
        non_zero_channels = {
            i for col in mask_values if isinstance(col, tuple) for i, val in enumerate(col[:3]) if val != 0
        }
        if non_zero_channels == {2}:
            active_channel_idx = 2
            active_channel_name = "Red (BGR index 2)"
        elif non_zero_channels == {1}:
            active_channel_idx = 1
            active_channel_name = "Green (BGR index 1)"
        elif non_zero_channels == {0}:
            active_channel_idx = 0
            active_channel_name = "Blue (BGR index 0)"
        if active_channel_name:
            print(f"  Note: Mask stores StencilValue in {active_channel_name} channel as BGR=(0, 0, v).")

    for key, parts in data.items():
        print(f"\n  Checking JSON key '{key}' ({len(parts)} entries):")
        missing = []
        json_stencil_values = set()

        for entry in parts:
            name = entry.get("Name")
            stencil = entry.get("StencilValue")
            json_stencil_values.add(stencil)

            if mask_ndim == 2 or channels_equal:
                matched = stencil in mask_values
            elif active_channel_idx is not None:
                expected = [0, 0, 0]
                expected[active_channel_idx] = stencil
                matched = tuple(expected) in mask_values
            else:
                matched = (stencil, stencil, stencil) in mask_values

            status = "OK" if matched else "NOT_IN_MASK"
            if not matched:
                missing.append((name, stencil))
            print(f"    [{status}] StencilValue={stencil:>3} -> {name}")

        present_count = len(parts) - len(missing)
        print(f"  SUMMARY: {present_count}/{len(parts)} parts present in mask.")
        if missing:
            print(f"  Parts NOT found in mask ({len(missing)}, likely occluded/not visible in this view): {missing}")

        if mask_ndim == 2 or channels_equal:
            extra_in_mask = sorted(v for v in mask_values if v not in json_stencil_values)
        elif active_channel_idx is not None:
            present_ids = {
                col[active_channel_idx] for col in mask_values if isinstance(col, tuple)
            }
            extra_in_mask = sorted(v for v in present_ids if v not in json_stencil_values)
        else:
            extra_in_mask = []
        print(f"  Extra mask values not listed in JSON (e.g. background 0): {extra_in_mask}")


def save_align_check(folder: Path, bg: np.ndarray, fg: np.ndarray) -> Path:
    print("\n--- 4. Saving align_check.png ---")
    bg_bgr = to_bgr(bg)
    fg_bgr = to_bgr(fg)
    bg_h, bg_w = bg_bgr.shape[:2]
    fg_h, fg_w = fg_bgr.shape[:2]

    if (fg_w, fg_h) != (bg_w, bg_h):
        interp = cv2.INTER_AREA if (fg_w > bg_w or fg_h > bg_h) else cv2.INTER_LINEAR
        fg_resized = cv2.resize(fg_bgr, (bg_w, bg_h), interpolation=interp)
        print(f"  Resized FG_00 from ({fg_w}, {fg_h}) to ({bg_w}, {bg_h})")
    else:
        fg_resized = fg_bgr
        print(f"  FG_00 already matches BG_00 size ({bg_w}, {bg_h})")

    blended = cv2.addWeighted(bg_bgr, 0.5, fg_resized, 0.5, 0.0)
    out_path = folder / "align_check.png"
    cv2.imwrite(str(out_path), blended)
    print(f"  Saved {out_path}")
    return out_path


def save_contact_sheet(folder: Path, images: dict[str, np.ndarray]) -> Path | None:
    print("\n--- 5. Saving contact_sheet.png ---")
    ordered_names = ["BG_00.png"] + sorted(
        name for name in images if name.startswith("BG_00_TestImage")
    )
    available = [name for name in ordered_names if name in images]

    if len(available) <= 1:
        print(f"  Only {available} present (no TestImage files); skipping contact sheet.")
        return None

    target_h = 600
    tiles = []
    for name in available:
        img_bgr = to_bgr(images[name])
        h, w = img_bgr.shape[:2]
        scale = target_h / h
        target_w = max(1, int(round(w * scale)))
        resized = cv2.resize(img_bgr, (target_w, target_h), interpolation=cv2.INTER_AREA)

        # Draw label banner at top-left
        label = f"{name} ({w}x{h})"
        cv2.rectangle(resized, (0, 0), (min(target_w, 420), 36), (0, 0, 0), -1)
        cv2.putText(
            resized,
            label,
            (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        tiles.append(resized)

    sheet = np.hstack(tiles)
    out_path = folder / "contact_sheet.png"
    cv2.imwrite(str(out_path), sheet)
    print(f"  Saved {out_path} with {len(tiles)} tiles, shape={sheet.shape}")
    return out_path


def inspect_folder(folder: Path) -> None:
    print("=" * 72)
    print(f"INSPECTING FOLDER: {folder}")
    print("=" * 72)

    images = inspect_images(folder)

    mask_path = folder / "Mask_00_00.bmp"
    if mask_path.name in images:
        mask = images[mask_path.name]
        mask_values = inspect_mask(mask_path, mask)
        channels_equal = (
            mask.ndim == 2
            or bool(
                np.all(mask[:, :, 0] == mask[:, :, 1])
                and np.all(mask[:, :, 1] == mask[:, :, 2])
            )
        )
    else:
        print("\nWARNING: Mask_00_00.bmp not found.")
        mask = None
        mask_values = set()
        channels_equal = False

    json_path = folder / "0000.json"
    if json_path.exists() and mask is not None:
        inspect_json(json_path, mask_values, mask.ndim, channels_equal)
    else:
        print("\nWARNING: 0000.json or mask missing.")

    if "BG_00.png" in images and "FG_00.png" in images:
        save_align_check(folder, images["BG_00.png"], images["FG_00.png"])
    else:
        print("\nWARNING: BG_00.png or FG_00.png missing.")

    save_contact_sheet(folder, images)


def main() -> None:
    default_root = Path(__file__).resolve().parent / "AI_sample_CAD"
    parser = argparse.ArgumentParser(description="Inspect CAD2Real dataset folders.")
    parser.add_argument(
        "folders",
        nargs="*",
        type=Path,
        default=[default_root, default_root / "TestCase2"],
        help="Folders to inspect (defaults to AI_sample_CAD and AI_sample_CAD/TestCase2).",
    )
    args = parser.parse_args()
    for folder in args.folders:
        inspect_folder(folder)


if __name__ == "__main__":
    main()
