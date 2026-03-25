"""
Red Block Detector — ZED Mini on macOS (no ZED SDK required)
=============================================================
The ZED SDK requires CUDA (NVIDIA GPU) and does NOT run on Mac.
Instead this script opens the ZED Mini as a plain USB UVC camera
via OpenCV, which works on any OS with no drivers needed.

The ZED Mini presents as a SINGLE wide camera outputting both eyes
side-by-side in one frame (e.g. 2560x720 for HD mode).
We split that into LEFT and RIGHT, run stereo depth matching,
then detect the red block with HSV colour masking.

Dependencies (all pip-installable, no CUDA needed):
    pip install opencv-python numpy pyserial

Usage:
    python host_vision_zed.py
    python host_vision_zed.py --port /dev/tty.usbmodem* --no-arm

Controls (OpenCV window must be focused):
    Q      - Quit
    P      - Pause/resume arm movement
    H      - Send arm to home position
    Space  - Reset pick sequence
    C      - Calibrate — capture stereo calibration frame pair
    D      - Toggle depth visualisation overlay
"""

import argparse
import time
import math
import glob
import numpy as np
import cv2
import serial
import serial.tools.list_ports

# ==============================================================================
# CONFIGURATION
# ==============================================================================

# --- ZED Mini camera settings ---
# The ZED Mini shows up as a UVC device. On Mac it is usually index 0 or 1.
# Run `python -c "import cv2; [print(i) for i in range(5) if cv2.VideoCapture(i).isOpened()]"`
# to find the right index if the default doesn't work.
ZED_CAMERA_INDEX = 0

# ZED Mini native resolutions (both eyes combined side-by-side):
#   HD2K  : 4416 x 1242  @ 15fps  ← highest quality, slowest
#   HD1080: 3840 x 1080  @ 30fps
#   HD720 : 2560 x 720   @ 60fps  ← recommended for real-time pick & place
#   VGA   : 1344 x 376   @ 100fps
ZED_WIDTH  = 2560
ZED_HEIGHT = 720
ZED_FPS    = 60

# --- ZED Mini stereo calibration parameters (factory defaults for HD720) ---
# These are approximate. For higher depth accuracy, calibrate your specific
# unit using the ZED Calibration tool or OpenCV's stereoCalibrate().
# Focal length in pixels at HD720:
FX = 700.0
FY = 700.0
# Principal point (image centre):
CX = ZED_WIDTH // 4   # centre of the LEFT half-image
CY = ZED_HEIGHT // 2
# Baseline: distance between the two ZED Mini lenses in metres
BASELINE_M = 0.063   # 63mm for ZED Mini

# --- Red block HSV detection thresholds ---
# Red wraps around 0/180 in HSV so we use two ranges.
# Tune LOWER/UPPER values if your lighting changes.
RED_LOWER_1 = np.array([0,   120,  80])
RED_UPPER_1 = np.array([10,  255, 255])
RED_LOWER_2 = np.array([165, 120,  80])
RED_UPPER_2 = np.array([180, 255, 255])
MIN_BLOB_AREA = 400    # ignore tiny noise blobs (pixels²)

# --- Stereo matching (OpenCV StereoSGBM) ---
# These values work well for the ZED Mini at HD720.
# Increase num_disparities if the arm is further away.
STEREO_MIN_DISP   = 0
STEREO_NUM_DISP   = 96   # must be divisible by 16
STEREO_BLOCK_SIZE = 5    # odd number 3-11

# --- Arm configuration (copy from host_vision.py, metres here for consistency) ---
ARM = {
    "l1_m": 0.150,
    "l2_m": 0.150,
    "base_height_m": 0.060,
    "reach_min_m": 0.050,
    "reach_max_m": 0.280,
}

SERVO_MAP = {
    "base":     0,
    "shoulder": 1,
    "elbow":    2,
    "wrist":    3,
    "gripper":  4,
}

GRIPPER_OPEN_DEG  = 160
GRIPPER_CLOSE_DEG = 60

# Camera mounting offset from arm base (metres)
CAMERA_OFFSET_X_M =  0.00
CAMERA_OFFSET_Z_M =  0.20   # camera sits 20cm in front of arm base

SERIAL_PORT = None   # auto-detected; or set to e.g. "/dev/tty.usbmodem14201"
BAUD_RATE   = 115200


# ==============================================================================
# CAMERA — ZED Mini via plain OpenCV (no ZED SDK)
# ==============================================================================
class ZEDMiniCamera:
    """
    Opens the ZED Mini as a standard USB UVC camera.
    Splits the side-by-side stereo frame into left and right images.
    Computes a disparity map using OpenCV StereoSGBM.
    """

    def __init__(self, index=ZED_CAMERA_INDEX):
        self.cap = cv2.VideoCapture(index)
        if not self.cap.isOpened():
            raise RuntimeError(
                f"Could not open camera at index {index}.\n"
                "Try indices 0, 1, 2 or check System Preferences → Privacy → Camera."
            )

        # Request the native ZED resolution. If the camera doesn't honour this
        # it will fall back to whatever it supports — the frame split still works.
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH,  ZED_WIDTH)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, ZED_HEIGHT)
        self.cap.set(cv2.CAP_PROP_FPS,          ZED_FPS)

        # Confirm what we actually got
        w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        print(f"[Camera] ZED Mini opened at {w}x{h} @ {fps:.0f}fps")
        self.half_w = w // 2
        self.h = h

        # Stereo matcher
        self.stereo = cv2.StereoSGBM_create(
            minDisparity=STEREO_MIN_DISP,
            numDisparities=STEREO_NUM_DISP,
            blockSize=STEREO_BLOCK_SIZE,
            P1=8  * 3 * STEREO_BLOCK_SIZE ** 2,
            P2=32 * 3 * STEREO_BLOCK_SIZE ** 2,
            disp12MaxDiff=1,
            uniquenessRatio=10,
            speckleWindowSize=100,
            speckleRange=32,
            preFilterCap=63,
            mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
        )

    def get_frames(self):
        """
        Returns (left_bgr, right_bgr, disparity_float32) or (None, None, None).
        disparity_float32 is in pixels; convert to depth with depth = f*B/d.
        """
        ok, frame = self.cap.read()
        if not ok or frame is None:
            return None, None, None

        left  = frame[:, :self.half_w]
        right = frame[:, self.half_w:]

        # Compute disparity on greyscale for speed
        left_gray  = cv2.cvtColor(left,  cv2.COLOR_BGR2GRAY)
        right_gray = cv2.cvtColor(right, cv2.COLOR_BGR2GRAY)
        disp_raw   = self.stereo.compute(left_gray, right_gray)
        # StereoSGBM returns fixed-point with factor 16
        disparity  = disp_raw.astype(np.float32) / 16.0

        return left, right, disparity

    def disparity_to_depth_m(self, disparity_pixels):
        """
        Convert a disparity value (pixels) to depth (metres).
        depth = (focal_length * baseline) / disparity
        """
        if disparity_pixels <= 0:
            return None
        return (FX * BASELINE_M) / disparity_pixels

    def pixel_to_3d_m(self, disparity_map, px, py, kernel=7):
        """
        Returns (x_m, y_m, z_m) in camera coordinates for left-image pixel (px,py).
        Uses a median kernel to reduce noise.
        """
        h, w = disparity_map.shape
        x0 = max(0, px - kernel // 2)
        y0 = max(0, py - kernel // 2)
        x1 = min(w, px + kernel // 2 + 1)
        y1 = min(h, py + kernel // 2 + 1)
        patch = disparity_map[y0:y1, x0:x1]
        valid = patch[patch > 1.0]   # discard invalid/zero disparities
        if valid.size == 0:
            return None
        d = float(np.median(valid))
        z = self.disparity_to_depth_m(d)
        if z is None:
            return None
        x = (px - CX) * z / FX
        y = (py - CY) * z / FY
        return (x, y, z)

    def release(self):
        self.cap.release()


# ==============================================================================
# RED BLOCK DETECTOR
# ==============================================================================
def detect_red_block(left_bgr):
    """
    Detects the largest red region in the left image using HSV colour masking.
    Returns (cx, cy, area, bounding_rect) or None if nothing found.
    """
    hsv = cv2.cvtColor(left_bgr, cv2.COLOR_BGR2HSV)

    mask1 = cv2.inRange(hsv, RED_LOWER_1, RED_UPPER_1)
    mask2 = cv2.inRange(hsv, RED_LOWER_2, RED_UPPER_2)
    mask  = cv2.bitwise_or(mask1, mask2)

    # Morphological cleanup — remove noise and fill small holes
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    # Pick the largest contour
    best = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(best)
    if area < MIN_BLOB_AREA:
        return None

    x, y, w, h = cv2.boundingRect(best)
    cx = x + w // 2
    cy = y + h // 2
    return cx, cy, area, (x, y, w, h)


# ==============================================================================
# SERIAL COMMUNICATION (same protocol as Arduino firmware)
# ==============================================================================
class ArduinoComm:
    def __init__(self, port, baud=115200, timeout=1.0):
        self.ser = serial.Serial(port, baud, timeout=timeout)
        time.sleep(2.5)
        self.ser.flushInput()
        self.ser.write(b"?\n")
        reply = self.ser.readline().decode(errors="ignore").strip()
        if "READY" not in reply:
            print(f"[Serial] Warning: expected READY, got '{reply}'")
        else:
            print(f"[Serial] Arduino READY on {port}")

    def send_angles(self, angle_dict):
        parts = [f"S{sid},{int(max(0, min(180, round(ang))))}"
                 for sid, ang in angle_dict.items()]
        self.ser.write((";".join(parts) + ";\n").encode())

    def home(self):         self.ser.write(b"H\n")
    def open_gripper(self): self.ser.write(b"O\n")
    def close_gripper(self):self.ser.write(b"C\n")
    def close(self):        self.ser.close()


# ==============================================================================
# INVERSE KINEMATICS
# ==============================================================================
def solve_ik(x_m, y_m, z_m):
    l1 = ARM["l1_m"]
    l2 = ARM["l2_m"]

    base_deg = math.degrees(math.atan2(x_m, z_m)) + 90.0
    reach  = math.sqrt(x_m**2 + z_m**2)
    height = y_m - ARM["base_height_m"]
    dist   = math.sqrt(reach**2 + height**2)

    if dist < ARM["reach_min_m"] or dist > ARM["reach_max_m"]:
        return None

    cos_e = (dist**2 - l1**2 - l2**2) / (2 * l1 * l2)
    cos_e = float(np.clip(cos_e, -1.0, 1.0))
    elbow_rad = math.acos(cos_e)
    alpha = math.atan2(height, reach)
    beta  = math.atan2(l2 * math.sin(elbow_rad), l1 + l2 * math.cos(elbow_rad))

    return {
        "base":     base_deg,
        "shoulder": math.degrees(alpha - beta) + 90.0,
        "elbow":    math.degrees(elbow_rad),
        "wrist":    90.0,
    }


# ==============================================================================
# PICK STATE MACHINE (identical logic, units now in metres)
# ==============================================================================
class PickStateMachine:
    def __init__(self, arm_comm):
        self.arm   = arm_comm
        self.state = "SEARCH"
        self.t0    = time.time()

    def update(self, block_pos_m):
        elapsed = time.time() - self.t0

        if self.state == "SEARCH":
            if block_pos_m:
                self._go("APPROACH")
            return "Searching for red block..."

        elif self.state == "APPROACH":
            if not block_pos_m:
                self._go("SEARCH"); return "Block lost"
            ax, ay, az = block_pos_m
            above = solve_ik(ax, ay + 0.08, az)
            if above: self._send(above)
            if elapsed > 2.0: self._go("DESCEND")
            return "Approaching block..."

        elif self.state == "DESCEND":
            if block_pos_m:
                a = solve_ik(*block_pos_m)
                if a: self._send(a)
            if elapsed > 1.5: self._go("GRIP")
            return "Descending to block..."

        elif self.state == "GRIP":
            self.arm.close_gripper()
            if elapsed > 1.0: self._go("LIFT")
            return "Gripping block..."

        elif self.state == "LIFT":
            a = solve_ik(0, 0.15, 0.20)
            if a: self._send(a)
            if elapsed > 2.0: self._go("DONE")
            return "Lifting block!"

        elif self.state == "DONE":
            return "Pick complete. Press Space to reset."
        return ""

    def reset(self):
        self.arm.open_gripper()
        self.arm.home()
        self.state = "SEARCH"
        self.t0 = time.time()

    def _go(self, s):
        print(f"[State] {self.state} → {s}")
        self.state = s
        self.t0 = time.time()

    def _send(self, named):
        self.arm.send_angles({SERVO_MAP[k]: v for k, v in named.items() if k in SERVO_MAP})


# ==============================================================================
# COORDINATE TRANSFORM: camera → arm base
# ==============================================================================
def cam_to_arm(cx, cy, cz):
    return (
        cx + CAMERA_OFFSET_X_M,
        -cy,                          # camera Y is down; arm Y is up
        cz - CAMERA_OFFSET_Z_M,
    )


# ==============================================================================
# AUTO-DETECT ARDUINO PORT
# ==============================================================================
def find_arduino():
    for p in serial.tools.list_ports.comports():
        desc = (p.description or "") + (p.manufacturer or "")
        if any(k in desc for k in ("Arduino", "CH340", "CP210", "SLAB")):
            return p.device
    # macOS tty pattern for common USB-serial chips
    candidates = (glob.glob("/dev/tty.usbmodem*") +
                  glob.glob("/dev/tty.usbserial*") +
                  glob.glob("/dev/tty.SLAB*"))
    return candidates[0] if candidates else None


# ==============================================================================
# MAIN
# ==============================================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port",   default=None)
    parser.add_argument("--index",  type=int, default=ZED_CAMERA_INDEX,
                        help="OpenCV camera index (try 0, 1, 2)")
    parser.add_argument("--no-arm", action="store_true")
    parser.add_argument("--tune",   action="store_true",
                        help="Show HSV sliders to tune red detection live")
    args = parser.parse_args()

    # Serial / Arduino
    arm_comm = sm = None
    if not args.no_arm:
        port = args.port or find_arduino() or SERIAL_PORT
        if port:
            try:
                arm_comm = ArduinoComm(port, BAUD_RATE)
                sm = PickStateMachine(arm_comm)
                arm_comm.home()
            except Exception as e:
                print(f"[Serial] Could not open {port}: {e}\nRunning vision-only.")
        else:
            print("[Serial] No Arduino found. Running vision-only. Use --port to specify.")

    # Camera
    cam = ZEDMiniCamera(index=args.index)

    # Optional HSV tuning window
    if args.tune:
        cv2.namedWindow("HSV Tune")
        cv2.createTrackbar("H lo1", "HSV Tune", int(RED_LOWER_1[0]), 180, lambda x: None)
        cv2.createTrackbar("H hi1", "HSV Tune", int(RED_UPPER_1[0]), 180, lambda x: None)
        cv2.createTrackbar("H lo2", "HSV Tune", int(RED_LOWER_2[0]), 180, lambda x: None)
        cv2.createTrackbar("H hi2", "HSV Tune", int(RED_UPPER_2[0]), 180, lambda x: None)
        cv2.createTrackbar("S min", "HSV Tune", int(RED_LOWER_1[1]), 255, lambda x: None)
        cv2.createTrackbar("V min", "HSV Tune", int(RED_LOWER_1[2]), 255, lambda x: None)

    show_depth = False
    paused = False
    print("\nControls: Q=quit  P=pause  H=home  Space=reset  D=depth overlay")
    if args.tune:
        print("         --tune mode: adjust HSV sliders in 'HSV Tune' window")

    while True:
        left, right, disparity = cam.get_frames()
        if left is None:
            continue

        display = left.copy()

        # ── Update HSV thresholds from sliders if tuning ──────────────────
        if args.tune:
            hlo1 = cv2.getTrackbarPos("H lo1", "HSV Tune")
            hhi1 = cv2.getTrackbarPos("H hi1", "HSV Tune")
            hlo2 = cv2.getTrackbarPos("H lo2", "HSV Tune")
            hhi2 = cv2.getTrackbarPos("H hi2", "HSV Tune")
            smin = cv2.getTrackbarPos("S min", "HSV Tune")
            vmin = cv2.getTrackbarPos("V min", "HSV Tune")
            RED_LOWER_1[:] = [hlo1, smin, vmin]
            RED_UPPER_1[:] = [hhi1, 255,  255 ]
            RED_LOWER_2[:] = [hlo2, smin, vmin]
            RED_UPPER_2[:] = [hhi2, 255,  255 ]

        # ── Depth overlay ──────────────────────────────────────────────────
        if show_depth and disparity is not None:
            norm_disp = cv2.normalize(
                np.clip(disparity, 0, STEREO_NUM_DISP),
                None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U
            )
            depth_colour = cv2.applyColorMap(norm_disp, cv2.COLORMAP_TURBO)
            display = cv2.addWeighted(display, 0.55, depth_colour, 0.45, 0)

        # ── Red block detection ────────────────────────────────────────────
        detection = detect_red_block(left)
        block_arm_pos = None
        status = "No red block detected"

        if detection:
            cx, cy, area, (bx, by, bw, bh) = detection

            # Get 3-D position from disparity map
            pos_cam = cam.pixel_to_3d_m(disparity, cx, cy)

            if pos_cam and pos_cam[2] > 0.02:  # sanity check: > 2cm depth
                block_arm_pos = cam_to_arm(*pos_cam)
                ax, ay, az = block_arm_pos
                status = (f"Block @ arm  X:{ax*100:.0f}cm  Y:{ay*100:.0f}cm  "
                          f"Z:{az*100:.0f}cm  area:{area:.0f}px²")

                # Draw detection box
                cv2.rectangle(display, (bx, by), (bx+bw, by+bh), (0, 60, 220), 2)
                cv2.circle(display, (cx, cy), 5, (0, 60, 220), -1)
                depth_cm = pos_cam[2] * 100
                cv2.putText(display, f"{depth_cm:.0f}cm",
                            (bx, max(by - 8, 12)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 60, 220), 2)
            else:
                # Detected colour but depth failed — show without depth
                cv2.rectangle(display, (bx, by), (bx+bw, by+bh), (0, 180, 255), 2)
                status = f"Red block found (no depth at this distance)  area:{area:.0f}px²"

        # ── State machine ──────────────────────────────────────────────────
        if sm and not paused:
            sm_status = sm.update(block_arm_pos)
            if sm_status:
                status = sm_status

        # ── HUD ───────────────────────────────────────────────────────────
        cv2.putText(display, status, (10, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        mode = ("PAUSED" if paused else
                (sm.state if sm else "VISION ONLY") +
                ("  [DEPTH]" if show_depth else ""))
        cv2.putText(display, mode, (10, display.shape[0] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 255), 1)

        cv2.imshow("Red Block Detector — Q:quit P:pause H:home Spc:reset D:depth", display)
        key = cv2.waitKey(1) & 0xFF

        if   key == ord('q'): break
        elif key == ord('p'): paused = not paused
        elif key == ord('h') and arm_comm: arm_comm.home()
        elif key == ord('d'): show_depth = not show_depth
        elif key == ord(' ') and sm: sm.reset()

    cam.release()
    cv2.destroyAllWindows()
    if arm_comm:
        arm_comm.home()
        time.sleep(1.5)
        arm_comm.close()
    print("Done.")


if __name__ == "__main__":
    main()
