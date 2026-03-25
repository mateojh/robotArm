# System Architecture

## Overview

This system uses a ZED Mini stereo camera to detect coloured blocks on a
surface, compute their 3-D position, and command a 4-DOF robotic arm to
pick them up.  It runs entirely on a host computer (macOS/Linux) with no
GPU or ZED SDK required.

---

## Module Dependency Graph

```
main.py
  ├── src/config.py          ← all tunable constants
  ├── src/camera.py          ← ZED Mini capture + stereo depth
  ├── src/detector.py        ← colour + shape block detection
  ├── src/kinematics.py      ← IK solver + coordinate transforms
  ├── src/arm_comm.py        ← Arduino serial protocol
  └── src/state_machine.py   ← pick-and-place FSM
        ├── kinematics.py
        └── arm_comm.py
```

---

## Data Flow

```
┌─────────────┐  raw side-by-side  ┌──────────────────┐
│  ZED Mini   │──────────────────►│  ZEDMiniCamera   │
│  (USB UVC)  │                   │  .get_frames()   │
└─────────────┘                   └──────┬───────────┘
                                          │ left_bgr, right_bgr, disparity
                         ┌────────────────┼────────────────┐
                         ▼                ▼                ▼
               ┌──────────────┐  ┌──────────────┐  ┌─────────────────┐
               │detect_objects│  │enrich_with_  │  │build_depth_     │
               │(colour+shape)│  │depth()       │  │colormap()       │
               └──────┬───────┘  └──────┬───────┘  └──────┬──────────┘
                      │                 │                  │ (display only)
                      └─────────────────┘
                                  │ list[Detection] with depth_m
                                  ▼
                         ┌─────────────────┐
                         │  cam_to_arm()   │  coordinate transform
                         └────────┬────────┘
                                  │ (x_m, y_m, z_m) in arm frame
                                  ▼
                         ┌─────────────────┐
                         │PickStateMachine │
                         │  .update()      │
                         └────────┬────────┘
                                  │ target angles via solve_ik()
                                  ▼
                         ┌─────────────────┐
                         │  ArduinoComm    │
                         │  .send_angles() │
                         └────────┬────────┘
                                  │ serial bytes "S0,90;S1,75;\n"
                                  ▼
                         ┌─────────────────┐
                         │    Arduino      │  servo PWM signals
                         └────────┬────────┘
                                  │
                                  ▼
                         ┌─────────────────┐
                         │  Robotic Arm    │
                         │  (4 servos +    │
                         │   gripper)      │
                         └─────────────────┘
```

---

## Coordinate Systems

Three coordinate frames are used:

### 1. Camera Frame (OpenCV/ZED convention)
- **+X** → right (when facing the scene)
- **+Y** → downward
- **+Z** → forward (depth, into the scene)
- Origin: left camera optical centre

### 2. Arm Base Frame
- **+X** → right
- **+Y** → upward (opposite of camera Y)
- **+Z** → forward (depth)
- Origin: shoulder pivot point on the arm base

### 3. Servo Angle Frame
- Each joint angle is in degrees, `[0, 180]`
- 90° = neutral / straight

The transform `cam_to_arm(cx, cy, cz)` converts frame 1 → frame 2:
```
arm_x = cam_x + CAMERA_OFFSET_X_M
arm_y = -cam_y
arm_z = cam_z - CAMERA_OFFSET_Z_M
```

---

## Stereo Depth Pipeline

```
left_gray, right_gray
      │
      ▼
StereoSGBM.compute()        ← primary left-right disparity
      │
      ├── (if WLS enabled)
      │   createRightMatcher().compute()
      │   WLSFilter.filter()  ← smoothed, hole-filled disparity
      │
      ▼
disparity_float32 / 16      ← fixed-point scale correction
      │
      ▼
pixel_to_3d_m(px, py)       ← median over 7×7 patch
      │
      ▼
depth_m = (FX × BASELINE) / disparity
x_m     = (px - CX) × depth_m / FX
y_m     = (py - CY) × depth_m / FY
```

---

## Detection Pipeline

```
left_bgr
   │
   ▼
cv2.cvtColor → HSV
   │
   ├── _build_colour_mask()    inRange × 2 ranges → combined mask
   │
   ├── _exclude_skin()         remove skin-tone overlap (red only)
   │
   ├── _clean_mask()           morphological open + close
   │
   ▼
cv2.findContours()
   │
   ▼  (per contour)
_score_contour()
   ├── area gate          [MIN_BLOB_AREA, MAX_BLOB_AREA]
   ├── aspect ratio gate  [ASPECT_RATIO_MIN, ASPECT_RATIO_MAX]
   ├── solidity gate      ≥ SOLIDITY_MIN
   ├── convexity gate     ≥ CONVEXITY_MIN
   └── corner count gate  [CORNER_COUNT_MIN, CORNER_COUNT_MAX]
        │
        ▼  confidence = (solidity + convexity) / 2 × corner_bonus
        │
        ▼ (if confidence ≥ DETECTION_CONFIDENCE_MIN)
   Detection(colour, cx, cy, area, bbox, confidence, depth_m)
```

---

## Pick-and-Place FSM

| State    | Entry condition          | Action                          | Exit condition      |
|----------|--------------------------|----------------------------------|---------------------|
| SEARCH   | (initial / reset)        | idle                             | block visible       |
| APPROACH | block detected           | move arm 8 cm above block        | 2 s elapsed         |
| DESCEND  | approach timer done      | move arm to block position       | 1.5 s elapsed       |
| GRIP     | descend timer done       | close gripper                    | 1 s elapsed         |
| LIFT     | gripper closed           | move arm to safe carry position  | 2 s elapsed         |
| PLACE    | (extend for drop zone)   | move arm to place target         | 1.5 s elapsed       |
| DONE     | pick complete            | wait for reset key               | Space pressed       |

---

## Arduino Serial Protocol

All commands are ASCII, newline-terminated:

| Command          | Description                              |
|------------------|------------------------------------------|
| `?`              | Ping — Arduino replies `READY`           |
| `H`              | Home all servos                          |
| `O`              | Open gripper                             |
| `C`              | Close gripper                            |
| `S<id>,<angle>;` | Set servo `id` to `angle` degrees        |

Multiple servo commands can be batched:
```
S0,90;S1,75;S2,45;S3,90;
```

---

## Key Design Decisions

1. **No ZED SDK** — The ZED Mini works as a plain USB UVC device on macOS.
   OpenCV's StereoSGBM provides depth without CUDA.

2. **HSV S_MIN = 150** — The primary fix for face false-positives.  Human
   skin in the reddish hue band (H=0–22) has saturation < 130 in most
   lighting.  Painted red blocks have S > 150.

3. **Shape validation** — Contour solidity, convexity, aspect ratio, and
   corner count filter out faces, hands, cables, and circular objects.

4. **Velocity-limited servo motion** — `interpolate_angles()` limits each
   servo to MAX_SERVO_STEP_DEG per frame, preventing sudden jerks.

5. **Modular structure** — Each concern (camera, detection, IK, serial, FSM)
   is a separate file so components can be tested and replaced independently.
