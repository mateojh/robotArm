# API Reference — `arm_comm.py`

## Overview

Manages the serial connection to the Arduino servo controller and provides
a clean Python API for all arm commands.

---

## Class `ArduinoComm`

```python
ArduinoComm(port: str, baud: int = 115200, timeout: float = 1.0)
```

**Constructor parameters:**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `port` | `str` | — | Serial port, e.g. `"/dev/tty.usbmodem14201"` |
| `baud` | `int` | `115200` | Baud rate (must match Arduino firmware) |
| `timeout` | `float` | `1.0` | Serial read timeout (seconds) |

**Constructor behaviour:**
1. Opens the serial port.
2. Sleeps 2.5 s for Arduino boot / reset.
3. Sends `"?\n"` handshake.
4. Reads reply — warns if not `"READY"` but continues.

**Raises:** `serial.SerialException` on port open failure.

---

### Methods

#### `send_angles()`

```python
def send_angles(angle_dict: dict[str, float]) -> None
```

Sends multiple servo angles in one serial packet.

| Parameter | Type | Description |
|-----------|------|-------------|
| `angle_dict` | `dict[str, float]` | Joint name → angle (degrees) |

Valid joint names: `"base"`, `"shoulder"`, `"elbow"`, `"wrist"`, `"gripper"`

**Clamping:** angles are clamped to `[0, 180]` before sending.

**Wire format:** `"S0,90;S1,75;S2,45;\n"`

**Example:**
```python
arm.send_angles({"base": 90, "shoulder": 75, "elbow": 60, "wrist": 90})
```

---

#### `send_raw_angles()`

```python
def send_raw_angles(servo_id_to_angle: dict[int, float]) -> None
```

Like `send_angles()` but accepts numeric servo IDs instead of joint names.
Useful for direct channel control or debugging.

---

#### `home()`

```python
def home() -> None
```

Sends `"H\n"` — moves all servos to firmware-defined home positions.

---

#### `open_gripper()`

```python
def open_gripper() -> None
```

Sends `"O\n"` — opens gripper to `GRIPPER_OPEN_DEG` (160°).

---

#### `close_gripper()`

```python
def close_gripper() -> None
```

Sends `"C\n"` — closes gripper to `GRIPPER_CLOSE_DEG` (60°).

---

#### `set_gripper()`

```python
def set_gripper(angle_deg: float) -> None
```

Sets gripper to an arbitrary angle. Useful for partial grips.

---

#### `close()`

```python
def close() -> None
```

Closes the serial port. Always call on program exit.

---

## Function `find_arduino()`

```python
def find_arduino() -> str | None
```

Auto-detects the Arduino's serial port.

**Search order:**
1. Scan all serial ports, match description/manufacturer containing:
   `"Arduino"`, `"CH340"`, `"CP210"`, `"SLAB"`, `"Genuino"`, `"FT232"`
2. Fallback: glob macOS patterns:
   `/dev/tty.usbmodem*`, `/dev/tty.usbserial*`, `/dev/tty.SLAB*`

**Returns:** Device path string, or `None` if not found.

---

## Arduino Serial Protocol Reference

All commands are ASCII strings terminated by `\n`.

| Command | Direction | Description |
|---------|-----------|-------------|
| `?\n` | Host → Arduino | Ping / handshake |
| `READY\n` | Arduino → Host | Reply to `?` |
| `H\n` | Host → Arduino | Home all servos |
| `O\n` | Host → Arduino | Open gripper |
| `C\n` | Host → Arduino | Close gripper |
| `S<id>,<angle>;\n` | Host → Arduino | Set servo `id` to `angle`° |

**Batched servo command:**
```
S0,90;S1,75;S2,45;S3,90;\n
```
(Multiple `S<id>,<angle>;` tokens can be joined on one line.)

**Servo ID mapping:**

| ID | Joint |
|----|-------|
| 0 | Base |
| 1 | Shoulder |
| 2 | Elbow |
| 3 | Wrist |
| 4 | Gripper |

---

## Troubleshooting

| Symptom | Cause | Fix |
|---------|-------|-----|
| `SerialException: [Errno 16] Resource busy` | Port already open by another process | Close Arduino IDE / other tools |
| `Warning: expected READY, got ''` | Arduino still booting | Increase sleep in constructor or reset Arduino |
| Servos jerk violently on first command | No angle interpolation | Use `PickStateMachine._smooth_send()` |
| Port not found on macOS | macOS Ventura USB changes | `ls /dev/tty.usb*` to find port manually |
