# API Reference — `state_machine.py`

## Overview

Implements the finite state machine (FSM) that sequences the full pick-and-place
operation.  The FSM is updated once per camera frame (~16 ms at 60 fps) with
the current block position.

---

## Class `PickStateMachine`

```python
PickStateMachine(arm_comm: ArduinoComm)
```

| Parameter | Type | Description |
|-----------|------|-------------|
| `arm_comm` | `ArduinoComm` | Open serial connection to Arduino |

---

### Methods

#### `update()`

```python
def update(block_pos_m: tuple[float, float, float] | None) -> str
```

Advance the FSM by one tick.  Must be called every frame.

| Parameter | Type | Description |
|-----------|------|-------------|
| `block_pos_m` | `(x, y, z)` in metres or `None` | Block position in arm frame |

**Returns:** Human-readable status string for the HUD.

**Side effects:** May call `arm_comm.send_angles()`, `arm_comm.close_gripper()`,
or `arm_comm.open_gripper()`.

---

#### `reset()`

```python
def reset() -> None
```

Returns arm to home, opens gripper, resets state to `SEARCH`.
Called when the user presses Space.

---

### State Descriptions

| State | Block required | Actions | Duration |
|-------|---------------|---------|----------|
| `SEARCH` | No | Idle, wait for block | Until block visible |
| `APPROACH` | Yes | Move arm 8 cm above block | 2.0 s |
| `DESCEND` | Preferred | Move arm to block position | 1.5 s |
| `GRIP` | No | Close gripper | 1.0 s |
| `LIFT` | No | Move to (0, 0.15, 0.20) m | 2.0 s |
| `PLACE` | No | (Extend for drop zone) | 1.5 s |
| `DONE` | No | Wait for Space | Until Space pressed |

---

### State Diagram

```
           ┌────────────────────────────────────┐
           │                RESET               │
           └──────────────┬─────────────────────┘
                          │
                          ▼
 ┌──────────┐  detected  ┌──────────┐
 │  SEARCH  │───────────►│ APPROACH │
 └──────────┘            └────┬─────┘
      ▲   block lost          │ 2 s
      │                       ▼
      │               ┌────────────┐
      └── block lost ─│  DESCEND   │
                      └─────┬──────┘
                             │ 1.5 s
                             ▼
                      ┌────────────┐
                      │    GRIP    │
                      └─────┬──────┘
                             │ 1 s
                             ▼
                      ┌────────────┐
                      │    LIFT    │
                      └─────┬──────┘
                             │ 2 s
                             ▼
                      ┌────────────┐
                      │    DONE    │◄── [Space] → RESET
                      └────────────┘
```

---

### Motion Smoothing

The `_smooth_send()` internal method calls `interpolate_angles()` from
`kinematics.py` before every servo command.  This limits each joint to
`MAX_SERVO_STEP_DEG` (5°) per frame.

```
frame 1: current=[90,90,90,90] target=[90,75,60,90] → send [90, 85, 65, 90]
frame 2: current=[90,85,65,90] target=[90,75,60,90] → send [90, 80, 60, 90]
frame 3: current=[90,80,60,90] target=[90,75,60,90] → send [90, 75, 60, 90]
```

This prevents sudden servo jumps that could knock the block or damage the
mechanism.

---

### Extending the FSM

#### Adding a Place Target

Edit `state_machine.py`:

```python
PLACE_TARGET_M = (0.20, 0.05, 0.15)   # x, y, z in arm frame

def _state_lift(self, elapsed) -> str:
    angles = solve_ik(*_LIFT_TARGET_M)
    if angles:
        self._smooth_send(angles)
    if elapsed > 2.0:
        self._transition("PLACE")     # ← change DONE to PLACE
    return "Lifting block!"

def _state_place(self, elapsed) -> str:
    angles = solve_ik(*PLACE_TARGET_M)
    if angles:
        self._smooth_send(angles)
    if elapsed > 1.5:
        self.arm.open_gripper()
        self._transition("DONE")
    return "Placing block..."
```

#### Retry Logic

```python
def _state_approach(self, block_pos_m, elapsed) -> str:
    if not block_pos_m:
        self._lost_count = getattr(self, "_lost_count", 0) + 1
        if self._lost_count > 30:    # 30 frames = ~0.5 s of lost block
            self._transition("SEARCH")
            self._lost_count = 0
        return "Block momentarily lost..."
    self._lost_count = 0
    ...
```
