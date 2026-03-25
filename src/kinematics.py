"""
kinematics.py — Inverse kinematics and coordinate transforms.

Provides:
  - 3-DOF IK solver for a 2-link planar arm with base rotation.
  - Camera-frame to arm-base-frame coordinate transform.
  - Optional wrist orientation to keep the gripper level with the table.

All distances are in metres; all angles are in degrees unless noted.

References
----------
[1] Craig, J.J. — Introduction to Robotics: Mechanics and Control, 3e.
    Chapter 3 (Spatial Descriptions) and Chapter 4 (Manipulator Kinematics).
[2] ZED Mini coordinate system — stereo camera convention: X right, Y down,
    Z forward (depth).
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np

from config import ARM, CAMERA_OFFSET_X_M, CAMERA_OFFSET_Z_M


# ---------------------------------------------------------------------------
# Coordinate transform — camera frame → arm base frame
# ---------------------------------------------------------------------------

def cam_to_arm(
    cx_m: float,
    cy_m: float,
    cz_m: float,
) -> tuple[float, float, float]:
    """
    Transform a 3-D point from camera coordinates to arm base coordinates.

    The camera uses the standard OpenCV/ZED convention:
        +X → right,  +Y → down,  +Z → forward (depth)

    The arm base uses the convention expected by ``solve_ik()``:
        +X → right (same),  +Y → up,  +Z → forward (depth)

    The camera is mounted at a fixed offset relative to the arm base:
        CAMERA_OFFSET_X_M — lateral shift (usually 0)
        CAMERA_OFFSET_Z_M — forward shift (camera is in front of arm)

    Parameters
    ----------
    cx_m, cy_m, cz_m : float
        Object position in camera frame (metres).

    Returns
    -------
    (ax_m, ay_m, az_m) : tuple of float
        Object position in arm base frame (metres).

    Example
    -------
    >>> ax, ay, az = cam_to_arm(0.01, -0.05, 0.35)
    """
    ax = cx_m + CAMERA_OFFSET_X_M
    ay = -cy_m                          # camera Y is down; arm Y is up
    az = cz_m - CAMERA_OFFSET_Z_M
    return (ax, ay, az)


# ---------------------------------------------------------------------------
# Inverse kinematics
# ---------------------------------------------------------------------------

def solve_ik(
    x_m: float,
    y_m: float,
    z_m: float,
    elbow_up: bool = True,
) -> Optional[dict[str, float]]:
    """
    Compute servo angles for a 4-DOF arm to place the end-effector at (x,y,z).

    The arm has:
        • Base rotation around vertical Z axis.
        • Shoulder and elbow joints in the vertical plane.
        • Wrist joint (kept level with the table in this implementation).

    Coordinate convention (arm base frame):
        • X — positive to the right when facing the arm
        • Y — positive upward
        • Z — positive toward the scene (depth)

    Parameters
    ----------
    x_m : float
        Target lateral position in metres.
    y_m : float
        Target height in metres (absolute, not relative to base).
    z_m : float
        Target forward depth in metres.
    elbow_up : bool
        True = elbow-up configuration (arm folds upward over target).
        False = elbow-down configuration (arm arches below).
        Default True avoids collisions with the table surface.

    Returns
    -------
    dict with keys "base", "shoulder", "elbow", "wrist"
        Servo angles in degrees, each clamped to [0, 180].
    None
        If the target is outside the reachable workspace.

    Raises
    ------
    (No exceptions — unreachable targets return None silently.)

    Notes
    -----
    Wrist angle is computed to keep the gripper horizontal (parallel to table):
        wrist = 90° - (shoulder - 90°) - elbow  (approximate levelling)

    Example
    -------
    >>> angles = solve_ik(0.10, 0.05, 0.20)
    >>> if angles:
    ...     print(angles)
    {'base': 90.0, 'shoulder': ..., 'elbow': ..., 'wrist': ...}
    """
    l1 = ARM["l1_m"]
    l2 = ARM["l2_m"]

    # ── Base rotation ─────────────────────────────────────────────────────
    # atan2(x, z) gives the horizontal angle from the arm's forward direction.
    # +90° maps 0 rad to the 90° servo centre position.
    base_deg = math.degrees(math.atan2(x_m, z_m)) + 90.0

    # ── Horizontal reach and vertical height ──────────────────────────────
    reach  = math.sqrt(x_m ** 2 + z_m ** 2)
    height = y_m - ARM["base_height_m"]

    # Distance from shoulder pivot to end-effector target
    dist = math.sqrt(reach ** 2 + height ** 2)

    # ── Reachability check ────────────────────────────────────────────────
    if dist < ARM["reach_min_m"] or dist > ARM["reach_max_m"]:
        return None

    # ── 2-link IK in the vertical plane ───────────────────────────────────
    # Law of cosines for the elbow angle:
    #   dist² = l1² + l2² - 2·l1·l2·cos(π - elbow_rad)
    # → cos(elbow_rad) = (dist² - l1² - l2²) / (2·l1·l2)
    cos_elbow = (dist ** 2 - l1 ** 2 - l2 ** 2) / (2.0 * l1 * l2)
    cos_elbow = float(np.clip(cos_elbow, -1.0, 1.0))

    elbow_rad = math.acos(cos_elbow)
    if not elbow_up:
        elbow_rad = -elbow_rad

    # Shoulder angle: angle to target + correction for forearm
    alpha = math.atan2(height, reach)
    beta  = math.atan2(l2 * math.sin(elbow_rad), l1 + l2 * math.cos(elbow_rad))
    shoulder_rad = alpha - beta

    shoulder_deg = math.degrees(shoulder_rad) + 90.0
    elbow_deg    = math.degrees(abs(elbow_rad))

    # ── Wrist levelling ───────────────────────────────────────────────────
    # Keep the gripper parallel to the table:
    #   total_arm_pitch = shoulder_offset + elbow_offset (relative to horizontal)
    # wrist compensates so gripper stays horizontal.
    # Wrist compensation to keep gripper horizontal (parallel to table).
    # Physical joint angles (measured from horizontal):
    shoulder_physical_deg = shoulder_deg - 90.0
    elbow_physical_deg    = math.degrees(abs(elbow_rad))
    # Sum of shoulder + elbow + wrist = 0 for level gripper
    wrist_deg = -(shoulder_physical_deg + elbow_physical_deg) + 90.0

    return {
        "base":     _clamp(base_deg),
        "shoulder": _clamp(shoulder_deg),
        "elbow":    _clamp(elbow_deg),
        "wrist":    _clamp(wrist_deg),
    }


def _clamp(deg: float, lo: float = 0.0, hi: float = 180.0) -> float:
    """Clamp an angle to the servo's physical range [lo, hi]."""
    return float(max(lo, min(hi, deg)))


def interpolate_angles(
    current: dict[str, float],
    target: dict[str, float],
    max_step: float,
) -> dict[str, float]:
    """
    Step each servo angle toward a target by at most ``max_step`` degrees.

    Produces smooth, velocity-limited motion instead of instant snapping.

    Parameters
    ----------
    current : dict[str, float]
        Current servo angles keyed by joint name.
    target : dict[str, float]
        Desired servo angles keyed by joint name.
    max_step : float
        Maximum change per joint per call (degrees).

    Returns
    -------
    dict[str, float]
        New angles, one step closer to ``target``.

    Example
    -------
    >>> curr = {"base": 90, "shoulder": 90, "elbow": 45, "wrist": 90}
    >>> tgt  = {"base": 110, "shoulder": 75, "elbow": 60, "wrist": 85}
    >>> next_pos = interpolate_angles(curr, tgt, max_step=5.0)
    """
    return {
        k: _clamp(current[k] + max(-max_step, min(max_step, target[k] - current[k])))
        for k in target
        if k in current
    }


def forward_kinematics(
    base_deg: float,
    shoulder_deg: float,
    elbow_deg: float,
) -> tuple[float, float, float]:
    """
    Compute end-effector position from joint angles (forward kinematics).

    Useful for verifying IK results and for visualisation.

    Parameters
    ----------
    base_deg : float
        Base servo angle in degrees.
    shoulder_deg : float
        Shoulder servo angle in degrees.
    elbow_deg : float
        Elbow servo angle in degrees.

    Returns
    -------
    (x_m, y_m, z_m) : tuple of float
        End-effector position in arm base frame (metres).
    """
    l1 = ARM["l1_m"]
    l2 = ARM["l2_m"]

    base_rad     = math.radians(base_deg - 90.0)
    shoulder_rad = math.radians(shoulder_deg - 90.0)
    elbow_rad    = math.radians(elbow_deg)

    # Position in the 2D arm plane (reach, height)
    reach  = (l1 * math.cos(shoulder_rad) +
               l2 * math.cos(shoulder_rad + elbow_rad))
    height = (l1 * math.sin(shoulder_rad) +
               l2 * math.sin(shoulder_rad + elbow_rad))

    x = reach * math.sin(base_rad)
    y = height + ARM["base_height_m"]
    z = reach * math.cos(base_rad)
    return (x, y, z)
