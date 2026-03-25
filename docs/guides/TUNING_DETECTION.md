# Detection Tuning Guide

## Quick Start

Run with the live HSV tuning window:
```bash
python main.py --no-arm --tune
```

The `HSV Tune` window shows six sliders.  Adjust until only the red block
appears white in the internal mask.

---

## Understanding HSV for Red

Red is special in OpenCV's HSV space: it wraps around the 0°/360° boundary,
so we need **two ranges**:

```
Range 1: H  0–10   (low red, orange-red)
Range 2: H 165–180 (high red, magenta-red)
```

Both ranges share the same S (saturation) and V (value) bounds.

### The Face Problem

Human skin sits at `H 0–22, S 20–140` in most lighting.  The original code
used `S_min = 120`, which overlapped with light skin tones.

**The fix: `S_min = 150`** — painted red blocks have S > 150; most skin does not.

If your block has faded paint or you're in dim lighting, lower `S_min` to 130
but compensate with **shape validation** (see below).

---

## Shape Validation Thresholds

These are in `config.py`.  Each one can be tightened or loosened independently.

### `SOLIDITY_MIN` (default 0.72)

```
solidity = contour_area / (bounding_box_width × bounding_box_height)
```

- Filled rectangle → ~0.85–0.95
- Human face → ~0.60–0.72 (has concave chin, eye sockets)
- **Increase** to 0.80 if you still get face hits
- **Decrease** to 0.65 if partially occluded blocks are missed

### `CONVEXITY_MIN` (default 0.80)

```
convexity = contour_area / convex_hull_area
```

- Rectangular block → ~0.92–0.98
- Curved/irregular shapes → ~0.70–0.80
- **Increase** to 0.88 to reject more non-rectangular shapes
- **Decrease** to 0.70 if deformed blocks are missed

### `ASPECT_RATIO_MIN/MAX` (default 0.30 / 3.20)

```
aspect = bbox_width / bbox_height
```

- Square block face-on → ~1.0
- Rectangular block at angle → ~0.5–2.0
- **Narrow range** (0.5–2.0) if blocks are always viewed face-on
- **Wide range** (0.25–4.0) if arm approaches from oblique angles

### `CORNER_COUNT_MIN/MAX` (default 4 / 8)

`approxPolyDP` polygon approximation corner count:

- Rectangle → 4 corners
- Foreshortened rectangle → 4–6 corners
- Blob / face contour → 8–20+ corners
- **Set MIN=4, MAX=6** for strictest block detection
- **Set MAX=10** if blocks appear very distorted or partially occluded

---

## Test Procedure

### Step 1: Baseline test

```bash
python main.py --no-arm
```

Hold your face in frame.  If a bounding box appears around it, proceed to
Step 2.

### Step 2: Live HSV tuning

```bash
python main.py --no-arm --tune
```

Watch the detection on screen:
1. Move `S min` slider right until face box disappears (usually 150–165)
2. Move `V min` slider right to remove shadow false positives
3. Verify block still detects — if not, back off `S min` slightly

### Step 3: Shape threshold testing

If face still shows after HSV tuning, in `config.py`:
```python
SOLIDITY_MIN  = 0.80   # was 0.72
CONVEXITY_MIN = 0.85   # was 0.80
```
Restart and test.

### Step 4: Save tuned values

Copy the slider positions back to `config.py`'s `RED_LOWER_1/2` and
`RED_UPPER_1/2` arrays.

---

## Multi-Colour Detection

To detect blue and green blocks simultaneously:

```bash
python main.py --no-arm --colours red blue green
```

Each colour has separate HSV ranges in `config.py`:
```python
BLUE_LOWER  = np.array([100, 150, 100])
BLUE_UPPER  = np.array([130, 255, 255])
GREEN_LOWER = np.array([ 40, 150, 100])
GREEN_UPPER = np.array([ 80, 255, 255])
```

Tune these using the same S_MIN principle: increase saturation floor to
reject low-saturation objects (denim, grass, sky).

---

## Lighting Recommendations

The HSV detector assumes consistent lighting.  For best results:

1. **Diffuse, neutral light** — avoid direct sunlight which saturates colours
2. **No strong colour casts** — yellowish incandescent bulbs shift all hue values
3. **Consistent brightness** — shadows can desaturate block edges
4. **LED work light** at 5000–6500 K is ideal

If lighting changes between sessions, re-run `--tune` and save new values.
