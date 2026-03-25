"""
config.py — Centralised configuration for the robotic arm vision system.

All tunable constants live here so they can be changed in one place without
hunting through multiple source files.  Import with:

    from config import *          # or
    import config as cfg; cfg.ZED_WIDTH
"""

import numpy as np

# ==============================================================================
# CAMERA
# ==============================================================================

# OpenCV camera index for the ZED Mini.
# Run: python -c "import cv2; [print(i) for i in range(5) if cv2.VideoCapture(i).isOpened()]"
ZED_CAMERA_INDEX = 0

# ZED Mini side-by-side resolutions (both eyes combined):
#   HD2K  : 4416×1242  @15 fps   ← highest quality, slowest
#   HD1080: 3840×1080  @30 fps
#   HD720 : 2560×720   @60 fps   ← recommended (real-time pick & place)
#   VGA   : 1344×376   @100 fps
ZED_WIDTH  = 2560
ZED_HEIGHT = 720
ZED_FPS    = 60

# ==============================================================================
# STEREO CALIBRATION  (factory approximation for ZED Mini @ HD720)
# ==============================================================================

# Focal length in pixels.
FX = 700.0
FY = 700.0

# Principal point — centre of the LEFT half-image.
CX = ZED_WIDTH  // 4
CY = ZED_HEIGHT // 2

# Stereo baseline: physical distance between the two lenses (metres).
BASELINE_M = 0.063   # 63 mm for ZED Mini

# ==============================================================================
# STEREO MATCHING  (OpenCV StereoSGBM)
# ==============================================================================

STEREO_MIN_DISP   = 16
STEREO_NUM_DISP   = 176  # must be divisible by 16; raise for far objects
STEREO_BLOCK_SIZE = 7    # odd, 3–11; larger = smoother but less detail

STEREO_SPECKLE_WINDOW = 150   # was 100
STEREO_SPECKLE_RANGE  = 2     # CRITICAL: was 32, high value merges depth regions
STEREO_UNIQUENESS     = 15    # was 10; rejects ambiguous matches

# WLS post-filter (disparity refinement — reduces holes and edge artefacts)
WLS_LAMBDA = 8000.0
WLS_SIGMA  = 1.5

# ==============================================================================
# RED BLOCK DETECTION  — HSV colour thresholds
# ==============================================================================
#
# Red wraps around 0/180 in OpenCV HSV, so two ranges are needed.
#
# KEY INSIGHT — skin vs. paint:
#   Human skin:       H 0–25,  S  20–140,  V 80–255
#   Bright red paint: H 0–10 or 165–180,  S 150–255,  V 100–255
#
# Setting S_MIN = 150 is the primary fix for face false-positives.
# A freshly painted red block has S > 150; skin rarely exceeds 130.
#
RED_LOWER_1 = np.array([  0, 160,  60], dtype=np.uint8)
RED_UPPER_1 = np.array([ 10, 255, 255], dtype=np.uint8)
RED_LOWER_2 = np.array([165, 160,  60], dtype=np.uint8)
RED_UPPER_2 = np.array([180, 255, 255], dtype=np.uint8)

# Additional colour targets (extend detect_objects() to enable these)
BLUE_LOWER  = np.array([100, 150, 100], dtype=np.uint8)
BLUE_UPPER  = np.array([130, 255, 255], dtype=np.uint8)
GREEN_LOWER = np.array([ 40, 150, 100], dtype=np.uint8)
GREEN_UPPER = np.array([ 80, 255, 255], dtype=np.uint8)

# ==============================================================================
# SHAPE VALIDATION  (filters out faces, hands, and other non-block shapes)
# ==============================================================================

# Area range (pixels²) — rejects noise AND giant false detections (whole faces).
MIN_BLOB_AREA    = 600       # was 400; increase reduces noise hits
MAX_BLOB_AREA    = 60_000    # prevents full-screen "blocks"

# Aspect ratio w/h.  Blocks are roughly square (0.5 – 2.0).
ASPECT_RATIO_MIN = 0.20
ASPECT_RATIO_MAX = 4.50

# Solidity = contour_area / bounding_rect_area.
# Rectangles score ~0.85+; faces and circles score ~0.65–0.75.
SOLIDITY_MIN = 0.60

# Convexity = contour_area / convex_hull_area.
# Convex shapes (blocks) score ~0.90+; concave shapes score lower.
CONVEXITY_MIN = 0.70

# Number of corners returned by cv2.approxPolyDP.
# Rectangles → 4; allow 4–8 to handle slight blurring / foreshortening.
CORNER_COUNT_MIN = 4
CORNER_COUNT_MAX = 12

# Confidence threshold to accept a detection (0–1 scale).
DETECTION_CONFIDENCE_MIN = 0.60

# ==============================================================================
# ROBOTIC ARM GEOMETRY
# ==============================================================================

ARM = {
    "l1_m":          0.150,   # upper-arm link length (metres)
    "l2_m":          0.150,   # forearm link length (metres)
    "base_height_m": 0.060,   # height of shoulder pivot above table (metres)
    "reach_min_m":   0.050,   # minimum reachable radius (avoid singularity)
    "reach_max_m":   0.280,   # maximum reachable radius
}

# Servo channel mapping (PCA9685 or Arduino servo indices)
SERVO_MAP = {
    "base":     0,
    "shoulder": 1,
    "elbow":    2,
    "wrist":    3,
    "gripper":  4,
}

GRIPPER_OPEN_DEG  = 160
GRIPPER_CLOSE_DEG = 60

# Maximum angular velocity (degrees per control loop iteration).
# Lower = smoother, slower.  Higher = faster, potentially jerky.
MAX_SERVO_STEP_DEG = 5.0

# ==============================================================================
# COORDINATE TRANSFORMS  (camera frame → arm base frame)
# ==============================================================================

# Physical offset of the camera optical centre from the arm base origin.
#   X: lateral offset (positive = right when facing the arm)
#   Z: forward offset (camera sits in front of arm base)
CAMERA_OFFSET_X_M =  0.00
CAMERA_OFFSET_Z_M =  0.20   # camera 20 cm in front of arm base

# ==============================================================================
# SERIAL / ARDUINO
# ==============================================================================

SERIAL_PORT = None     # None = auto-detect; or "/dev/tty.usbmodem14201"
BAUD_RATE   = 115200
SERIAL_TIMEOUT = 1.0

# ==============================================================================
# DISPLAY
# ==============================================================================

# Colours (BGR)
COLOUR_BLOCK_BOX    = (0,  60, 220)    # blue-ish rectangle around block
COLOUR_BLOCK_NO_DEP = (0, 180, 255)    # orange when depth unavailable
COLOUR_TEXT         = (255, 255, 255)  # white HUD text
COLOUR_HUD_ACCENT   = (0,  200, 255)   # cyan mode text
COLOUR_DEPTH_NEAR   = (0,   0, 255)    # red  (close)
COLOUR_DEPTH_FAR    = (255, 0,   0)    # blue (far)

DISPLAY_SCALE = 1.0    # reduce < 1.0 to fit smaller screens (e.g. 0.75)
DEPTH_BAR_HEIGHT = 20  # px — height of the depth scale bar overlay
