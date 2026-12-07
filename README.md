# CAD2Real Verifier

Automated visual verification tool that compares CAD renders (`FG_00.png`), part stencil masks (`Mask_00_00.bmp`), and part-ID mappings (`0000.json`) against real inspection photos (`BG_00.png`, `BG_00_TestImage*.png`) to classify each CAD part as **present**, **absent**, or **uncertain**.

---

## Project Structure

- `inspect.py` — Dataset diagnostic script: prints image shapes/dtypes, unique mask colors/pixel counts, verifies `0000.json` entries against `Mask_00_00.bmp`, and saves `align_check.png` and `contact_sheet.png`.
- `check_parts.py` — Part-level verification pipeline: aligns CAD & masks to real images, scores every part, prints per-image tables, and renders `present_real.png`, `present_cad.png`, and `absent_real.png`.
- `AI_sample_CAD/` — Primary assembly dataset (`BG_00.png`, `BG_00_TestImage.png`, `BG_00_TestImage2.png`, `BG_00_TestImage3.png`, `FG_00.png`, `Mask_00_00.bmp`, `0000.json`).
- `AI_sample_CAD/TestCase2/` — Second assembly dataset (`BG_00.png`, `FG_00.png`, `Mask_00_00.bmp`, `0000.json`), featuring synthetic flat-shaded CAD colors and two missing M8 bolts (empty holes) in the real photo.

> **Mask encoding note:** In both datasets, `Mask_00_00.bmp` is a 3-channel `uint8` BGR bitmap where `B = 0`, `G = 0`, and each part's `StencilValue` is stored in the **Red** channel (`BGR = (0, 0, StencilValue)`), with `0` as background.

---

## Usage

Activate or invoke the local virtual environment (`.venv`) containing `opencv-python`, `numpy`, and `pillow`:

### 1. Inspect Dataset & Alignment
```powershell
.\.venv\Scripts\python.exe inspect.py
```
Outputs `align_check.png` (and `contact_sheet.png` when `BG_00_TestImage*.png` files are present) inside each dataset folder.

### 2. Run Part Verification
Run on both `AI_sample_CAD` and `AI_sample_CAD/TestCase2` (auto-discovers `BG_00.png` and `BG_00_TestImage*.png`):
```powershell
.\.venv\Scripts\python.exe check_parts.py
```

Run on a specific folder (e.g., `TestCase2`):
```powershell
.\.venv\Scripts\python.exe check_parts.py --folders AI_sample_CAD\TestCase2
```

Run on specific real images within a folder:
```powershell
.\.venv\Scripts\python.exe check_parts.py --folders AI_sample_CAD --images BG_00.png BG_00_TestImage.png
```

Specify alignment mode explicitly (`auto` | `resize` | `sift` | `manual`):
```powershell
.\.venv\Scripts\python.exe check_parts.py --folders AI_sample_CAD\TestCase2 --align auto
```

### Outputs
For each real image `<stem>` (e.g., `BG_00`), overlays are saved under `<folder>/results/<stem>/`:
- `present_real.png` — Real photo with `present` parts highlighted in green, non-overlapping labels, and legend.
- `present_cad.png` — CAD render with `present` parts highlighted in green.
- `absent_real.png` — Real photo with `absent` parts highlighted in red.

---

## Method

1. **Mask Extraction & Cleaning (`INTER_NEAREST` only)**
   - Extracts the 2D `StencilValue` ID map from `Mask_00_00.bmp` and builds one binary (`0/255`) mask per entry in `0000.json`.
   - Any resizing or perspective warping of masks uses `cv2.INTER_NEAREST` exclusively to avoid creating bogus intermediate stencil IDs.
   - Applies a `3x3` morphological opening (`cv2.MORPH_OPEN`) to each part mask. Because `Mask_00_00.bmp` was rendered with anti-aliased boundaries, 1-pixel transition bands between neighboring parts (e.g., `(0 + 32) / 2 = 16`) otherwise leak onto occluded part IDs along silhouette edges.

2. **CAD-to-Real Alignment**
   - In `--align auto`, if `align_check.png` exists and `FG_00.png` matches the real image dimensions, `check_parts.py` performs resize-only alignment (confirming existing pixel registration).
   - Otherwise, it attempts **SIFT + Lowe's ratio test (0.75) + RANSAC homography** (`cv2.findHomography(..., cv2.RANSAC, 5.0)`, requiring at least 12 inliers and a non-degenerate determinant `0.05 < |det| < 20.0`) masked to the non-black CAD foreground.
   - If SIFT fails, it falls back to an **interactive 4+ point manual homography** (`cv2.setMouseCallback`) where the user clicks corresponding landmarks on the CAD render and real photo.

3. **Per-Part Scoring (`score_part`)**
   Both CAD and real images are converted to Gaussian-blurred (`5x5`) grayscale and normalized with CLAHE (`clipLimit=2.0`, `tileGridSize=(8,8)`). Each visible part (`visible_pixels >= 200`) is scored in `[0, 1]`:
   - **Outline Edge Match (`edge_score`)**: Evaluates CLAHE-Canny (`35, 110`) edge coverage along the part's boundary band (`dilate(5x5) - erode(5x5)`) and CAD edge recall within the dilated part region. Uses `5x5` real-edge dilation for components (`< 100,000` px) and `9x9` dilation for large enclosures/surfaces (`>= 100,000` px) to tolerate minor CAD-to-real perspective shifts. Both `edge_hit` and `cad_edge_recall` saturate at `0.42`.
   - **Real vs. CAD Crop Comparison (`crop_score`)**: Computes three lighting- and palette-invariant structural terms inside the part crop:
     - Gradient magnitude cosine similarity `g_cos`, normalized as `clip((g_cos - 0.12) / 0.22, 0, 1)` (weight `0.45`).
     - Unsigned gradient orientation similarity `sum(|g_cad · g_real|) / (||g_cad|| ||g_real||)`, normalized as `clip((ori - 0.09) / 0.18, 0, 1)` (weight `0.35`).
     - Raw gradient energy retention `clip(mean(|grad_real|) / max(mean(|grad_cad|), 2.5), 0, 1)` (weight `0.20`).
   - **Interior Texture Gating (components `< 100,000` px)**: Measures the non-flat pixel fraction `nf` (`raw_grad >= 1.5`) inside the `5x5`-eroded interior (`tex_gate = clip((nf - 0.15) / 0.50, 0, 1)`), penalizing painted-over flat regions (erased bolts) and solid brush defacements while preserving naturally smooth large plates (`Box`, `Side cover-1`).
   - **Combined Score**:
     - Large surfaces (`>= 100,000` px): `0.50 * edge_score + 0.50 * crop_score`.
     - Components (`< 100,000` px): `(0.30 * edge_score + 0.70 * crop_score) * (0.50 + 0.50 * tex_gate)`.

---

## Thresholds

| Parameter / Constant | Value | Meaning |
| --- | --- | --- |
| `MIN_VISIBLE_PIXELS` | `200` | Minimum pixels after `3x3` opening; parts below this are classified `uncertain` (occluded / not visible). |
| `LARGE_SURFACE_PIXELS` | `100,000` | Separates large housings/plates from smaller fasteners/washers for edge tolerance and texture gating. |
| `PRESENT_THRESHOLD` | `0.62` | `score >= 0.62` → **`present`** |
| `ABSENT_THRESHOLD` | `0.48` | `0.48 <= score < 0.62` → **`uncertain`**; `score < 0.48` → **`absent`** |

---

## Known Limitations

- **Occlusion & Anti-Aliased Mask Bleed**: Parts hidden behind the enclosure or behind larger bolts (18/32 parts in `AI_sample_CAD`, 24/32 in `TestCase2`) cannot be verified from a single camera view and are labeled `uncertain`. Conversely, anti-aliased boundary pixels in `Mask_00_00.bmp` can create fake stencil IDs along edges; `3x3` opening removes these, at the cost that genuinely visible micro-parts thinner than 3 px (`< 200` px) would also be treated as `uncertain`.
- **Lighting & Shadows**: Severe directional shadows, specular glare, or low-contrast regions can reduce local edge recall or interior contrast. CLAHE and unsigned gradient orientation mitigate moderate lighting changes, but extreme under/over-exposure can still push scores toward `uncertain`.
- **Viewpoint & Perspective Shift**: Even when pre-aligned, real photos exhibit slight perspective, lens distortion, and fabrication tolerances (e.g., `~3–5` px edge offsets on `TestCase2/Box`). The `9x9` large-surface edge dilation handles small shifts, while larger camera pose changes require homography re-alignment.
- **Cross-Domain SIFT Alignment**: Standard SIFT fails to match synthetic/flat-shaded CAD renders (`FG_00.png`) to real metallic photographs across texture and color domain gaps (`0` RANSAC inliers on `AI_sample_CAD`, `5` on `TestCase2`). Unaligned pairs will trigger the manual 4+ point click fallback unless a cross-modal/edge-based registration method is substituted.
- **Displaced / Rotated Fasteners**: Because scoring allows `5x5`–`7x7` spatial edge tolerance and orientation-invariant gradient matching, a fastener that is physically present but slightly shifted/rotated near its nominal mask (such as the top-right bolt in `BG_00_TestImage2.png`) will still score as `present` rather than flagging positional misalignment.
