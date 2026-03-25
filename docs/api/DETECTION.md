# API Reference — `detector.py`

## Overview

The detector uses a two-stage pipeline to reliably identify coloured rectangular
blocks in a stereo camera image:

1. **Colour masking** — HSV inRange with tightened saturation floor (S≥150)
   to reject skin tones and low-saturation objects.
2. **Shape validation** — Contour geometry checks (solidity, convexity, aspect
   ratio, corner count) to reject faces, shadows, cables, and circular objects.

---

## Data Class `Detection`

```python
@dataclass
class Detection:
    colour:     str                          # "red", "blue", "green"
    cx:         int                          # centroid x (pixels)
    cy:         int                          # centroid y (pixels)
    area:       float                        # contour area (pixels²)
    bbox:       tuple[int, int, int, int]    # (x, y, w, h) bounding box
    confidence: float                        # shape quality score [0, 1]
    depth_m:    float | None                 # depth in metres (None = unavailable)
    contour:    np.ndarray                   # raw OpenCV contour
```

---

## Public Functions

### `detect_objects()`

```python
def detect_objects(
    frame_bgr: ndarray,
    colours: Sequence[str] = ("red",),
) -> list[Detection]
```

Main entry point.  Detects all coloured rectangular blocks in a BGR frame.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `frame_bgr` | `ndarray (H,W,3) uint8` | — | Left-eye BGR camera image |
| `colours` | `Sequence[str]` | `["red"]` | Colour names to search for |

**Returns:** List of `Detection` objects sorted by confidence (descending).
Empty list if no valid blocks found.

**Supported colour names:** `"red"`, `"blue"`, `"green"`

**Processing steps per colour:**
1. Convert BGR → HSV
2. `_build_colour_mask()` — apply HSV thresholds
3. `_exclude_skin()` — remove skin-tone regions (red only)
4. `_clean_mask()` — morphological open + close
5. `findContours()` + `_score_contour()` per contour
6. Filter by `DETECTION_CONFIDENCE_MIN`

---

### `enrich_with_depth()`

```python
def enrich_with_depth(
    detections: list[Detection],
    disparity_map: ndarray,
    camera: ZEDMiniCamera,
) -> list[Detection]
```

Fills in the `depth_m` field for each Detection using the disparity map.
Mutates detections in-place and returns the same list.

| Parameter | Type | Description |
|-----------|------|-------------|
| `detections` | `list[Detection]` | Output of `detect_objects()` |
| `disparity_map` | `ndarray (H,W) float32` | From `ZEDMiniCamera.get_frames()` |
| `camera` | `ZEDMiniCamera` | Used to call `pixel_to_3d_m()` |

**Validity check:** `depth_m` is only set if the measured depth > 2 cm (sanity gate).

---

### `draw_detections()`

```python
def draw_detections(
    display: ndarray,
    detections: list[Detection],
) -> ndarray
```

Renders bounding boxes, labels, depth text, and confidence onto a display frame.
Modifies `display` in-place.

| Parameter | Type | Description |
|-----------|------|-------------|
| `display` | `ndarray (H,W,3) uint8` | BGR image to annotate |
| `detections` | `list[Detection]` | Validated detections |

**Renders per detection:**
- Coloured bounding rectangle
- Centre-point dot
- Depth in cm above the box (or "no depth")
- Confidence percentage + colour label

---

### `draw_depth_scale_bar()`

```python
def draw_depth_scale_bar(
    display: ndarray,
    min_m: float = 0.10,
    max_m: float = 1.00,
    bar_width: int = 20,
) -> ndarray
```

Draws a vertical TURBO colourmap depth scale bar on the right edge of the display.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `display` | `ndarray` | — | BGR image (modified in-place) |
| `min_m` | `float` | `0.10` | Minimum labelled depth |
| `max_m` | `float` | `1.00` | Maximum labelled depth |
| `bar_width` | `int` | `20` | Width of the colour strip (pixels) |

---

## Internal Functions

### `_build_colour_mask(hsv, colour)`

Applies HSV `inRange()` for all threshold pairs of a colour.
Returns a combined binary mask.

### `_exclude_skin(hsv, mask)`

Builds a skin-tone mask (`H 0–22, S 15–165, V 60–255`) and subtracts it from
the input mask (with dilation for edge safety).  Applied only to red detections
since skin tones overlap the red hue band.

### `_clean_mask(mask)`

Morphological open (removes noise) followed by close (fills holes).
Kernel: 7×7 ellipse, 2 iterations each pass.

### `_score_contour(contour)`

Computes a [0,1] confidence score for a contour.  Returns 0.0 if any
hard gate fails.

**Hard gates (reject = 0.0):**

| Check | Formula | Threshold |
|-------|---------|-----------|
| Area min | `contourArea(cnt)` | ≥ `MIN_BLOB_AREA` (600 px²) |
| Area max | `contourArea(cnt)` | ≤ `MAX_BLOB_AREA` (60 000 px²) |
| Aspect ratio | `w / h` | `[ASPECT_RATIO_MIN, ASPECT_RATIO_MAX]` = `[0.30, 3.20]` |
| Solidity | `area / (w×h)` | ≥ `SOLIDITY_MIN` (0.72) |
| Convexity | `area / hull_area` | ≥ `CONVEXITY_MIN` (0.80) |
| Corners | `len(approxPolyDP)` | `[CORNER_COUNT_MIN, CORNER_COUNT_MAX]` = `[4, 8]` |

**Continuous score:**
```
corner_bonus = 1.0 if 4 ≤ corners ≤ 6 else 0.75
score = ((solidity + convexity) / 2) × corner_bonus
```

---

## Why Faces Were Detected as Red Blocks

The original code had two issues:

1. **S_MIN = 120** — Human skin in the `H=0–10` band (reddish skin tones)
   can have `S = 120–140`.  The new value `S_MIN = 150` falls above typical
   skin saturation for most people under normal indoor lighting.

2. **No shape gate** — A face or hand has a roughly elliptical / circular
   contour.  The new `_score_contour()` checks:
   - **Solidity ≥ 0.72**: A rectangle fills ~85% of its bounding box;
     a face fills ~65–70% (rejected).
   - **Convexity ≥ 0.80**: A human face contour is less convex than a
     solid rectangular block.
   - **Corner count 4–8**: `approxPolyDP` on a face gives 8–20 corners
     (rejected); a box gives 4–6.

**Result:** The combined saturation floor + shape validator eliminates
virtually all face false-positives under normal lighting conditions.

---

## Configuration Parameters

| Constant | Value | Description |
|----------|-------|-------------|
| `RED_LOWER_1` | `[0, 150, 100]` | Red hue range 1 lower bound |
| `RED_UPPER_1` | `[10, 255, 255]` | Red hue range 1 upper bound |
| `RED_LOWER_2` | `[165, 150, 100]` | Red hue range 2 lower bound |
| `RED_UPPER_2` | `[180, 255, 255]` | Red hue range 2 upper bound |
| `MIN_BLOB_AREA` | `600` | Minimum contour area (pixels²) |
| `MAX_BLOB_AREA` | `60 000` | Maximum contour area (pixels²) |
| `ASPECT_RATIO_MIN` | `0.30` | Minimum w/h ratio |
| `ASPECT_RATIO_MAX` | `3.20` | Maximum w/h ratio |
| `SOLIDITY_MIN` | `0.72` | Minimum solidity score |
| `CONVEXITY_MIN` | `0.80` | Minimum convexity score |
| `CORNER_COUNT_MIN` | `4` | Minimum approxPolyDP corners |
| `CORNER_COUNT_MAX` | `8` | Maximum approxPolyDP corners |
| `DETECTION_CONFIDENCE_MIN` | `0.60` | Minimum confidence to accept |

---

## Tuning Guide

### Too many false positives (non-blocks detected)
- Increase `SOLIDITY_MIN` towards `0.80`
- Increase `CONVEXITY_MIN` towards `0.85`
- Increase `MIN_BLOB_AREA` if small patches are matching
- Tighten `ASPECT_RATIO_MIN` / `MAX` for more square blocks

### Missing real blocks (under-detection)
- Decrease `SOLIDITY_MIN` towards `0.65`
- Increase `MAX_BLOB_AREA` if blocks are large and close
- Use `--tune` flag to adjust HSV thresholds live
- Check saturation: painted blocks under dim lighting may have S < 150

### Face still detected
- Increase `RED_LOWER_1[1]` (S min) from 150 → 160–170
- Use `--tune` flag to observe live mask
