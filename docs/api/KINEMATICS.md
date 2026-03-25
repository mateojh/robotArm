# API Reference — `kinematics.py`

## Overview

Provides the mathematical backbone for arm control:
- **`solve_ik()`** — 3-DOF inverse kinematics (base rotation + 2-link planar arm)
- **`cam_to_arm()`** — coordinate transform from camera frame to arm base frame
- **`interpolate_angles()`** — velocity-limited servo motion (smooth movement)
- **`forward_kinematics()`** — forward kinematics for verification / visualisation

---

## Functions

### `cam_to_arm()`

```python
def cam_to_arm(cx_m, cy_m, cz_m) -> tuple[float, float, float]
```

Transforms a 3-D point from the camera coordinate frame to the arm base frame.

**Camera frame (OpenCV convention):**  `+X` right, `+Y` down, `+Z` forward

**Arm base frame:**  `+X` right, `+Y` up, `+Z` forward

| Parameter | Type | Description |
|-----------|------|-------------|
| `cx_m` | `float` | Camera-frame X (metres) |
| `cy_m` | `float` | Camera-frame Y, positive down (metres) |
| `cz_m` | `float` | Camera-frame Z / depth (metres) |

**Returns:** `(ax_m, ay_m, az_m)` in arm base frame.

**Transform:**
```
ax = cx + CAMERA_OFFSET_X_M          # lateral: direct copy + mount offset
ay = -cy                             # flip Y (camera=down, arm=up)
az = cz - CAMERA_OFFSET_Z_M         # forward: subtract camera mount offset
```

**Configure** `CAMERA_OFFSET_X_M` and `CAMERA_OFFSET_Z_M` in `config.py` to
match your physical camera mounting position.

---

### `solve_ik()`

```python
def solve_ik(
    x_m: float,
    y_m: float,
    z_m: float,
    elbow_up: bool = True,
) -> dict[str, float] | None
```

Computes joint angles to place the end-effector at `(x_m, y_m, z_m)` in the
arm base frame.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `x_m` | `float` | — | Lateral target (metres) |
| `y_m` | `float` | — | Vertical target, positive up (metres) |
| `z_m` | `float` | — | Forward depth target (metres) |
| `elbow_up` | `bool` | `True` | Elbow-up (True) or elbow-down (False) |

**Returns:**
```python
{
    "base":     float,    # degrees [0, 180]
    "shoulder": float,    # degrees [0, 180]
    "elbow":    float,    # degrees [0, 180]
    "wrist":    float,    # degrees [0, 180]
}
```
Returns `None` if the target is outside the reachable workspace.

**Mathematics:**

```
# Base rotation (horizontal sweep)
base_deg = atan2(x, z) × (180/π) + 90

# 2-link IK in the vertical plane
reach  = sqrt(x² + z²)
height = y - base_height_m
dist   = sqrt(reach² + height²)

# Law of cosines for elbow angle
cos_elbow = (dist² - l1² - l2²) / (2 × l1 × l2)
elbow_rad = acos(clip(cos_elbow, -1, 1))

# Shoulder angle
alpha        = atan2(height, reach)        # angle to target
beta         = atan2(l2×sin(elbow), l1 + l2×cos(elbow))  # forearm correction
shoulder_rad = alpha - beta

# Wrist levelling (keeps gripper horizontal)
wrist_deg = 90 - (shoulder_deg - 90) - elbow_deg
```

**Workspace limits** (`config.py`):
- `reach_min_m = 0.050 m` — avoids mechanical singularity near base
- `reach_max_m = 0.280 m` — physical arm reach (`l1 + l2 = 0.30 m`)

---

### `interpolate_angles()`

```python
def interpolate_angles(
    current: dict[str, float],
    target: dict[str, float],
    max_step: float,
) -> dict[str, float]
```

Steps each servo angle toward `target` by at most `max_step` degrees per call.
This produces smooth, velocity-limited motion instead of instant jumps.

| Parameter | Type | Description |
|-----------|------|-------------|
| `current` | `dict[str, float]` | Current servo angles |
| `target` | `dict[str, float]` | Desired servo angles |
| `max_step` | `float` | Max change per joint per call (degrees) |

**Returns:** New angle dict, one step closer to `target`.

**Default:** `MAX_SERVO_STEP_DEG = 5.0` degrees/frame.  At 60 fps, a 90°
move takes 3 seconds, which is intentionally safe.  Reduce for faster motion.

---

### `forward_kinematics()`

```python
def forward_kinematics(
    base_deg: float,
    shoulder_deg: float,
    elbow_deg: float,
) -> tuple[float, float, float]
```

Computes end-effector (x, y, z) from joint angles.  Useful for verifying
`solve_ik()` results.

| Parameter | Type | Description |
|-----------|------|-------------|
| `base_deg` | `float` | Base servo angle |
| `shoulder_deg` | `float` | Shoulder servo angle |
| `elbow_deg` | `float` | Elbow servo angle |

**Returns:** `(x_m, y_m, z_m)` in arm base frame.

**Verification pattern:**
```python
angles = solve_ik(0.10, 0.05, 0.20)
if angles:
    x, y, z = forward_kinematics(angles["base"], angles["shoulder"], angles["elbow"])
    assert abs(x - 0.10) < 0.005   # within 5 mm
```

---

### `_clamp()`

```python
def _clamp(deg: float, lo: float = 0.0, hi: float = 180.0) -> float
```

Internal helper — clamps a servo angle to `[lo, hi]`.

---

## Arm Configuration (`config.py`)

```python
ARM = {
    "l1_m":          0.150,   # upper arm length (metres)
    "l2_m":          0.150,   # forearm length (metres)
    "base_height_m": 0.060,   # shoulder height above table (metres)
    "reach_min_m":   0.050,   # minimum reach (metres)
    "reach_max_m":   0.280,   # maximum reach (metres)
}

CAMERA_OFFSET_X_M = 0.00     # camera lateral offset
CAMERA_OFFSET_Z_M = 0.20     # camera is 20 cm in front of arm base
```

---

## Servo Angle Convention

All servos operate in the range `[0°, 180°]`.

| Servo | Joint | 0° meaning | 90° meaning | 180° meaning |
|-------|-------|-----------|-------------|-------------|
| 0 | Base | full left | straight ahead | full right |
| 1 | Shoulder | arm down | arm horizontal | arm up |
| 2 | Elbow | arm fully straight | elbow at 90° | arm fully folded |
| 3 | Wrist | tilted down | level | tilted up |
| 4 | Gripper | closed | mid | fully open |

---

## Extending the IK

### Add a place target
```python
PLACE_TARGET_M = (0.20, 0.05, 0.15)   # x, y, z in arm frame
angles = solve_ik(*PLACE_TARGET_M)
```

### Elbow-down pick (reaching under an obstacle)
```python
angles = solve_ik(x, y, z, elbow_up=False)
```

### Verify reachability before commanding
```python
if solve_ik(x, y, z) is None:
    print(f"Target ({x:.3f}, {y:.3f}, {z:.3f}) m is out of reach")
```
