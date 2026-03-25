# Calibration Guide

## 1. Camera Index

The ZED Mini usually appears at index 0 on macOS.  If not:

```bash
python -c "import cv2; [print(i, cv2.VideoCapture(i).isOpened()) for i in range(5)]"
```

Pass the correct index with `--index N`.

---

## 2. Stereo Calibration Parameters

The defaults in `config.py` are **factory approximations** for the ZED Mini
at HD720 (2560×720).  For accurate depth at a specific distance, calibrate
your unit.

### Factory defaults (start here)

```python
FX = 700.0      # focal length x (pixels)
FY = 700.0      # focal length y (pixels)
CX = 640        # principal point x (centre of LEFT half = 2560/4)
CY = 360        # principal point y (720/2)
BASELINE_M = 0.063   # 63 mm baseline
```

### How to measure actual focal length

Place a known-size object (e.g. a 10 cm × 10 cm cube) at a known distance
(e.g. 0.40 m).  Measure its pixel width W_px in the left image.

```
FX = (W_px × distance_m) / width_m
FX = (measured_pixels × 0.40) / 0.10
```

### OpenCV stereoCalibrate (precise)

For the highest accuracy, use a 9×6 checkerboard:

```bash
python -c "
import cv2, numpy as np, glob
# Capture ~15 frame pairs with calibration board at different angles
# Save as left_00.png / right_00.png ... left_14.png / right_14.png
# Then run OpenCV stereoCalibrate()
"
```

Reference: `cv2.stereoCalibrate()` → saves `camera_matrix_L`, `camera_matrix_R`,
`dist_L`, `dist_R`, `R`, `T`.  Use `T[0]` as `BASELINE_M`.

---

## 3. Camera Mount Calibration

### Measure physical offsets

With a ruler, measure:
- `CAMERA_OFFSET_Z_M` — distance from arm base pivot to camera front glass (metres)
- `CAMERA_OFFSET_X_M` — lateral offset if camera is not centred over arm base

Update in `config.py`:
```python
CAMERA_OFFSET_X_M =  0.00   # metres
CAMERA_OFFSET_Z_M =  0.20   # metres
```

### Verify with known position

Place the block at a known position (e.g. directly below the camera at 0.30 m depth).
Run `--no-arm` and check reported `Z` value matches.

---

## 4. HSV Colour Calibration

Use the built-in tuning window:

```bash
python main.py --no-arm --tune
```

**Goal:** The white pixels in the `HSV Tune` preview should cover only the
target block, not the background or your face.

### Common adjustments

| Symptom | Adjustment |
|---------|-----------|
| Face still detected | Increase `S min` slider (try 160–170) |
| Block not detected | Decrease `S min` slider (try 130–140) |
| Background picked up | Increase `V min` slider |
| Block edge missed | Decrease `S min` slightly |

Once tuned, copy the slider values back to `config.py`:
```python
RED_LOWER_1 = np.array([H_lo1, S_min, V_min])
RED_UPPER_1 = np.array([H_hi1, 255, 255])
RED_LOWER_2 = np.array([H_lo2, S_min, V_min])
RED_UPPER_2 = np.array([H_hi2, 255, 255])
```

---

## 5. Depth Accuracy Verification

### Quick test

1. Place a block at exactly 0.30 m from the camera.
2. Run `python main.py --no-arm`
3. Observe the depth label on the block's bounding box.
4. Adjust `FX` until the reading matches.

### Expected accuracy

At 30 cm with the default parameters:
- ZED Mini @ HD720: ±1–2 cm is typical without full calibration.
- With `stereoCalibrate()` + WLS filter: ±0.5 cm is achievable.

### Depth is zero or noisy

1. Ensure `opencv-contrib-python` is installed (required for WLS filter).
2. Try `--no-wls` to disable WLS and see raw StereoSGBM output.
3. Increase `STEREO_NUM_DISP` (e.g. 128) for objects farther than 50 cm.
4. Ensure good ambient lighting — stereo needs texture in the scene.

---

## 6. Arm IK Calibration

### Set arm physical dimensions

Measure your arm's link lengths with a ruler:

```python
ARM = {
    "l1_m": 0.150,          # upper arm (shoulder to elbow)
    "l2_m": 0.150,          # forearm (elbow to wrist/end-effector)
    "base_height_m": 0.060, # shoulder pivot height above table
    "reach_min_m": 0.050,   # reduce if arm can reach closer
    "reach_max_m": 0.280,   # increase if arm links are longer
}
```

### Verify with forward kinematics

```python
from src.kinematics import solve_ik, forward_kinematics

target = (0.10, 0.05, 0.20)   # x, y, z metres
angles = solve_ik(*target)
if angles:
    result = forward_kinematics(angles["base"], angles["shoulder"], angles["elbow"])
    print(f"IK error: {[abs(a-b)*1000:.1f}mm" for a,b in zip(target, result)]}")
```

Error < 5 mm indicates good IK accuracy for your arm dimensions.
