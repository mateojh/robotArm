# Hardware Setup Guide

## Required Components

| Component | Notes |
|-----------|-------|
| ZED Mini stereo camera | Stereolabs ZED Mini (63 mm baseline) |
| 4-DOF robotic arm | 4 servos: base, shoulder, elbow, wrist |
| Gripper servo | 1 servo (servo ID 4) |
| Arduino (Uno/Mega/Nano) | Runs servo firmware |
| USB-A to USB-C cable | For ZED Mini (or USB-C to C if Mac) |
| USB-B / micro-USB cable | For Arduino |
| Power supply | 5V, ≥3A for servos |
| macOS/Linux laptop | Python 3.9+, OpenCV 4.x |

---

## Physical Setup

```
         [ZED Mini camera]
              |
              | (USB)
         [Laptop]
              |
              | (USB)
         [Arduino]
              |
          ───────────────────────────────────────
          S0     S1       S2     S3       S4
         Base  Shoulder  Elbow  Wrist  Gripper
```

### Camera Position

Mount the ZED Mini so that:
- It points at the workspace (table surface where blocks are placed)
- The camera is level (not tilted)
- Distance to workspace: 30–80 cm gives best stereo depth
- Camera is centred above the arm base ± 5 cm lateral tolerance

Measure and update in `config.py`:
```python
CAMERA_OFFSET_Z_M = 0.20   # distance from arm base to camera (metres)
CAMERA_OFFSET_X_M = 0.00   # lateral offset (0 if centred)
```

---

## Software Installation

```bash
# Create a virtual environment (recommended)
python3 -m venv venv
source venv/bin/activate

# Core dependencies
pip install opencv-python numpy pyserial

# For WLS disparity filter (recommended — better depth quality)
pip install opencv-contrib-python

# Verify OpenCV install
python -c "import cv2; print(cv2.__version__)"
```

> **Note:** If both `opencv-python` and `opencv-contrib-python` are installed,
> remove `opencv-python` first:
> ```bash
> pip uninstall opencv-python && pip install opencv-contrib-python
> ```

---

## Arduino Firmware Requirements

The Arduino firmware must implement this serial protocol:

```arduino
// Minimum required commands:
// "?\n"            → reply "READY\n"
// "H\n"            → home all servos
// "O\n"            → open gripper
// "C\n"            → close gripper
// "S<id>,<angle>;" → set servo id to angle degrees
```

Example minimal firmware:

```arduino
#include <Servo.h>

Servo servos[5];
const int pins[5] = {3, 5, 6, 9, 10};  // adjust to your wiring

void setup() {
  Serial.begin(115200);
  for (int i = 0; i < 5; i++) servos[i].attach(pins[i]);
  home();
  Serial.println("READY");
}

void loop() {
  if (Serial.available()) {
    String cmd = Serial.readStringUntil('\n');
    cmd.trim();
    if (cmd == "?") { Serial.println("READY"); }
    else if (cmd == "H") { home(); }
    else if (cmd == "O") { servos[4].write(160); }
    else if (cmd == "C") { servos[4].write(60); }
    else { parseServo(cmd); }
  }
}

void home() {
  for (int i = 0; i < 5; i++) servos[i].write(90);
}

void parseServo(String cmd) {
  int start = 0;
  while (start < cmd.length()) {
    int semi = cmd.indexOf(';', start);
    if (semi == -1) break;
    String token = cmd.substring(start, semi);
    int comma = token.indexOf(',');
    if (token.startsWith("S") && comma != -1) {
      int id  = token.substring(1, comma).toInt();
      int ang = token.substring(comma + 1).toInt();
      if (id >= 0 && id < 5) servos[id].write(constrain(ang, 0, 180));
    }
    start = semi + 1;
  }
}
```

---

## Servo Wiring

| Servo | Function | Arduino Pin (example) |
|-------|----------|-----------------------|
| 0 | Base rotation | D3 |
| 1 | Shoulder | D5 |
| 2 | Elbow | D6 |
| 3 | Wrist | D9 |
| 4 | Gripper | D10 |

> Use a **dedicated 5V power supply** for servos — do NOT power servos from the
> Arduino 5V pin.  Connect all grounds (servo supply GND + Arduino GND + laptop GND).

---

## First Run Checklist

- [ ] ZED Mini plugged in, camera permission granted (macOS System Preferences)
- [ ] Arduino plugged in and firmware uploaded
- [ ] Servo power supply connected and switched on
- [ ] Run `python main.py --no-arm` to verify camera opens
- [ ] Run `python main.py --no-arm --tune` and verify red block detected
- [ ] Verify face is NOT detected with tuned thresholds
- [ ] Run `python main.py` with Arduino connected
- [ ] Press `H` to home the arm — verify all servos move to 90°
- [ ] Place a red block and verify state machine transitions SEARCH → APPROACH

---

## Troubleshooting

| Problem | Solution |
|---------|----------|
| `RuntimeError: Could not open camera` | Try `--index 1` or `2`; check macOS camera privacy |
| No Arduino found | Use `--port /dev/tty.usbmodem...` explicitly |
| Arm doesn't move | Check servo power supply; verify baud rate matches firmware |
| Depth all zeros | Install `opencv-contrib-python`; try `--no-wls` |
| Block detected but arm doesn't reach | Adjust `CAMERA_OFFSET_Z_M`; check `ARM["reach_max_m"]` |
