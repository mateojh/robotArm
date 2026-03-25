"""
main.py — Robotic arm vision system entry point.

Red Block Detector + Stereo Depth + Robotic Arm Controller
==========================================================
Runs the full pipeline:
  1. Capture stereo frames from ZED Mini (no ZED SDK required).
  2. Detect coloured blocks using HSV colour masking + shape validation.
  3. Measure block depth via stereo disparity.
  4. Transform block coordinates from camera to arm frame.
  5. Drive the robotic arm via the pick-and-place state machine.

Usage
-----
    python main.py                          # auto-detect camera + Arduino
    python main.py --index 1               # ZED Mini on camera index 1
    python main.py --port /dev/tty.usb*    # specify Arduino port
    python main.py --no-arm                # vision only, no serial
    python main.py --tune                  # HSV live-tuning sliders
    python main.py --colours red blue      # detect red and blue blocks

Controls (OpenCV window must have focus)
----------------------------------------
    Q      — Quit
    P      — Pause / resume arm movement
    H      — Send arm to home position
    Space  — Reset pick sequence
    D      — Toggle stereo depth overlay
"""

import sys
import os
import argparse
import time

import cv2

# ---------------------------------------------------------------------------
# Add src/ to the path so we can import the modules cleanly
# ---------------------------------------------------------------------------
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from config import (
    ZED_CAMERA_INDEX, SERIAL_PORT, BAUD_RATE,
    COLOUR_TEXT, COLOUR_HUD_ACCENT,
    DISPLAY_SCALE,
    RED_LOWER_1, RED_UPPER_1, RED_LOWER_2, RED_UPPER_2,
)
from camera      import ZEDMiniCamera
from detector    import detect_objects, enrich_with_depth, draw_detections
from kinematics  import cam_to_arm
from arm_comm    import ArduinoComm, find_arduino
from state_machine import PickStateMachine


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Robotic arm vision controller")
    p.add_argument("--index",   type=int,   default=ZED_CAMERA_INDEX,
                   help="OpenCV camera index (default: %(default)s)")
    p.add_argument("--port",    default=None,
                   help="Arduino serial port (auto-detected if omitted)")
    p.add_argument("--no-arm",  action="store_true",
                   help="Run in vision-only mode (no serial connection)")
    p.add_argument("--tune",    action="store_true",
                   help="Show HSV sliders for live detection tuning")
    p.add_argument("--colours", nargs="+", default=["red"],
                   choices=["red", "blue", "green"],
                   help="Block colours to detect (default: red)")
    p.add_argument("--wls",     action="store_true",
                   help="Enable WLS disparity filter (smoother depth but slower)")
    return p.parse_args()


# ---------------------------------------------------------------------------
# HSV tuning window
# ---------------------------------------------------------------------------

def setup_tune_window() -> None:
    """Create the HSV tuning trackbar window."""
    cv2.namedWindow("HSV Tune")
    cv2.createTrackbar("H lo1", "HSV Tune", int(RED_LOWER_1[0]), 180, lambda _: None)
    cv2.createTrackbar("H hi1", "HSV Tune", int(RED_UPPER_1[0]), 180, lambda _: None)
    cv2.createTrackbar("H lo2", "HSV Tune", int(RED_LOWER_2[0]), 180, lambda _: None)
    cv2.createTrackbar("H hi2", "HSV Tune", int(RED_UPPER_2[0]), 180, lambda _: None)
    cv2.createTrackbar("S min", "HSV Tune", int(RED_LOWER_1[1]), 255, lambda _: None)
    cv2.createTrackbar("V min", "HSV Tune", int(RED_LOWER_1[2]), 255, lambda _: None)


def update_thresholds_from_sliders() -> None:
    """Read current trackbar positions and update the config arrays in place."""
    import numpy as np
    RED_LOWER_1[0] = cv2.getTrackbarPos("H lo1", "HSV Tune")
    RED_UPPER_1[0] = cv2.getTrackbarPos("H hi1", "HSV Tune")
    RED_LOWER_2[0] = cv2.getTrackbarPos("H lo2", "HSV Tune")
    RED_UPPER_2[0] = cv2.getTrackbarPos("H hi2", "HSV Tune")
    smin           = cv2.getTrackbarPos("S min", "HSV Tune")
    vmin           = cv2.getTrackbarPos("V min", "HSV Tune")
    RED_LOWER_1[1] = RED_LOWER_2[1] = smin
    RED_LOWER_1[2] = RED_LOWER_2[2] = vmin


# ---------------------------------------------------------------------------
# HUD rendering
# ---------------------------------------------------------------------------

def render_hud(
    display,
    status: str,
    fsm_state: str,
    paused: bool,
    show_depth: bool,
    detections,
) -> None:
    """Draw status text and mode indicator onto the display frame."""
    h, w = display.shape[:2]

    # Detection count badge (top-right)
    if detections:
        badge = f"{len(detections)} block(s) detected"
        cv2.putText(display, badge, (w - 250, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 220, 60), 1)

    # Status line (top-left)
    cv2.putText(display, status, (10, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOUR_TEXT, 1)

    # Mode indicator (bottom-left)
    if paused:
        mode = "PAUSED"
    else:
        mode = fsm_state if fsm_state else "VISION ONLY"
    if show_depth:
        mode += "  [DEPTH ON]"
    cv2.putText(display, mode, (10, h - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOUR_HUD_ACCENT, 1)

    # Key hint (bottom-right)
    hint = "Q:quit  P:pause  H:home  Spc:reset  D:depth"
    cv2.putText(display, hint, (10, h - 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, (160, 160, 160), 1)


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()

    # ── Serial / Arduino ──────────────────────────────────────────────────
    arm_comm = sm = None
    if not args.no_arm:
        port = args.port or find_arduino() or SERIAL_PORT
        if port:
            try:
                arm_comm = ArduinoComm(port, BAUD_RATE)
                sm       = PickStateMachine(arm_comm)
                arm_comm.home()
            except Exception as e:
                print(f"[Serial] Could not open {port}: {e}\n"
                      "         Running in vision-only mode.")
        else:
            print("[Serial] No Arduino found.  Running vision-only.")
            print("         Use --port /dev/tty.usbmodem... to specify one.")

    # ── Camera ────────────────────────────────────────────────────────────
    cam = ZEDMiniCamera(index=args.index, use_wls=args.wls)

    # ── Optional tuning window ────────────────────────────────────────────
    if args.tune:
        setup_tune_window()
        print("[Tune] HSV Tune window open — adjust sliders to refine detection.")

    # ── State flags ───────────────────────────────────────────────────────
    show_depth = False
    paused     = False

    print("\nControls: Q=quit  P=pause  H=home  Space=reset  D=depth overlay")
    if args.tune:
        print("          --tune active: use sliders in 'HSV Tune' window")

    # ── Main loop ─────────────────────────────────────────────────────────
    while True:
        left, right, disparity = cam.get_frames()
        if left is None:
            continue

        display = left.copy()

        # Update live HSV thresholds from tuning sliders
        if args.tune:
            update_thresholds_from_sliders()

        # ── Depth overlay (toggle with D) ─────────────────────────────────
        if show_depth and disparity is not None:
            depth_colour = cam.build_depth_colormap(disparity)
            display = cv2.addWeighted(display, 0.55, depth_colour, 0.45, 0)

        # ── Object detection ──────────────────────────────────────────────
        detections = detect_objects(left, colours=args.colours)

        # Annotate each detection with depth from disparity map
        if disparity is not None:
            enrich_with_depth(detections, disparity, cam)

        # Draw boxes, labels, depth values
        draw_detections(display, detections)

        # ── Arm control ───────────────────────────────────────────────────
        status  = "No blocks detected"
        block_arm_pos = None

        if detections:
            best = detections[0]   # highest confidence detection
            if best.depth_m is not None:
                # Get full 3-D position in camera frame
                pos_cam = cam.pixel_to_3d_m(disparity, best.cx, best.cy)
                if pos_cam:
                    block_arm_pos = cam_to_arm(*pos_cam)
                    ax, ay, az = block_arm_pos
                    status = (f"{best.colour.capitalize()} block  "
                              f"X:{ax*100:.0f}cm  Y:{ay*100:.0f}cm  Z:{az*100:.0f}cm  "
                              f"conf:{best.confidence*100:.0f}%")
            else:
                status = f"{best.colour.capitalize()} block (no depth)  conf:{best.confidence*100:.0f}%"

        if sm and not paused:
            sm_status = sm.update(block_arm_pos)
            if sm_status:
                status = sm_status

        # ── HUD ───────────────────────────────────────────────────────────
        fsm_state = sm.state if sm else ""
        render_hud(display, status, fsm_state, paused, show_depth, detections)

        # ── Scale display if configured ───────────────────────────────────
        if DISPLAY_SCALE != 1.0:
            h, w = display.shape[:2]
            display = cv2.resize(display, (int(w * DISPLAY_SCALE), int(h * DISPLAY_SCALE)))

        cv2.imshow("Robotic Arm Vision — Q:quit P:pause H:home Spc:reset D:depth", display)
        key = cv2.waitKey(1) & 0xFF

        if   key == ord('q'):                          break
        elif key == ord('p'):                          paused = not paused
        elif key == ord('h') and arm_comm:             arm_comm.home()
        elif key == ord('d'):                          show_depth = not show_depth
        elif key == ord(' ') and sm:                   sm.reset()

    # ── Cleanup ───────────────────────────────────────────────────────────
    cam.release()
    cv2.destroyAllWindows()
    if arm_comm:
        arm_comm.home()
        time.sleep(1.5)
        arm_comm.close()
    print("Done.")


if __name__ == "__main__":
    main()
