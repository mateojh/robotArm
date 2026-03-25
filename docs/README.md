# Robotic Arm Vision System — Documentation

## Project Summary

A stereo-vision guided pick-and-place system using a ZED Mini camera and a
4-DOF robotic arm, running entirely on macOS/Linux with no GPU required.

---

## Quick Start

```bash
cd robotarm

# Install dependencies
pip install opencv-contrib-python numpy pyserial

# Vision only (no arm)
python main.py --no-arm

# Full system (auto-detects Arduino)
python main.py

# Live HSV tuning (to fix face detection)
python main.py --no-arm --tune

# Multiple colour detection
python main.py --colours red blue green
```

---

## Controls

| Key | Action |
|-----|--------|
| `Q` | Quit |
| `P` | Pause / resume arm movement |
| `H` | Send arm to home position |
| `Space` | Reset pick sequence |
| `D` | Toggle stereo depth colour overlay |

---

## Documentation Index

### Architecture
- [ARCHITECTURE.md](ARCHITECTURE.md) — System design, data flow, coordinate systems, pipeline diagrams

### Calibration
- [CALIBRATION.md](CALIBRATION.md) — Camera, stereo, colour, arm IK calibration

### API Reference
| Module | Document |
|--------|----------|
| `src/camera.py` | [api/CAMERA.md](api/CAMERA.md) |
| `src/detector.py` | [api/DETECTION.md](api/DETECTION.md) |
| `src/kinematics.py` | [api/KINEMATICS.md](api/KINEMATICS.md) |
| `src/arm_comm.py` | [api/ARM_COMM.md](api/ARM_COMM.md) |
| `src/state_machine.py` | [api/STATE_MACHINE.md](api/STATE_MACHINE.md) |

### Guides
- [guides/TUNING_DETECTION.md](guides/TUNING_DETECTION.md) — How to tune HSV and shape thresholds
- [guides/HARDWARE_SETUP.md](guides/HARDWARE_SETUP.md) — Wiring, firmware, first-run checklist

---

## Key Improvements (v2)

### 1. Face False-Positive Fix
The original code detected faces as red blocks because `S_min = 120` overlapped
with skin tones.  The fix:
- **`S_min` raised to `150`** — skin saturation is typically < 130
- **Shape validator added** — solidity, convexity, aspect ratio, corner count
  gates all reject face/hand/circular contours

### 2. Modular Architecture
Single 534-line file split into focused modules:
```
src/config.py        — all constants in one place
src/camera.py        — ZED Mini stereo capture + depth
src/detector.py      — colour + shape detection
src/kinematics.py    — IK solver + coordinate transforms
src/arm_comm.py      — Arduino serial protocol
src/state_machine.py — pick-and-place FSM
main.py              — entry point + main loop
```

### 3. Always-On Distance Display
- Depth in cm shown on every detected block's bounding box
- Vertical TURBO colourmap depth scale bar always visible on right edge
- Depth overlay (D key) uses WLS-filtered disparity for cleaner visualisation

### 4. Smooth Servo Motion
`interpolate_angles()` limits each servo to 5°/frame, preventing jerks
that could knock blocks or damage servos.

### 5. WLS Disparity Filter
`opencv-contrib-python`'s Weighted Least Squares filter fills holes and
sharpens depth edges — typical improvement: ±2 cm → ±0.5 cm at 30 cm.

### 6. Multi-Colour Support
`--colours red blue green` detects all three simultaneously with separate
bounding box colours per object.

---

## File Structure

```
robotarm/
├── main.py                         ← entry point
├── host_vision_zed.py              ← original (kept for reference)
├── src/
│   ├── config.py                   ← all tunable constants
│   ├── camera.py                   ← ZEDMiniCamera class
│   ├── detector.py                 ← detection pipeline
│   ├── kinematics.py               ← IK + coordinate transforms
│   ├── arm_comm.py                 ← Arduino serial
│   └── state_machine.py            ← pick-and-place FSM
└── docs/
    ├── README.md                   ← this file
    ├── ARCHITECTURE.md             ← system design
    ├── CALIBRATION.md              ← calibration procedures
    ├── api/
    │   ├── CAMERA.md
    │   ├── DETECTION.md
    │   ├── KINEMATICS.md
    │   ├── ARM_COMM.md
    │   └── STATE_MACHINE.md
    └── guides/
        ├── TUNING_DETECTION.md
        └── HARDWARE_SETUP.md
```
