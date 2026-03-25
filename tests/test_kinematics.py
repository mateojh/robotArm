"""
tests/test_kinematics.py — Unit tests for the IK solver and transforms.

Run with:
    python -m pytest tests/ -v
    # or directly:
    python tests/test_kinematics.py
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import math
import unittest

from kinematics import solve_ik, forward_kinematics, cam_to_arm, interpolate_angles


class TestCamToArm(unittest.TestCase):
    """Coordinate transform: camera frame → arm frame."""

    def test_y_flip(self):
        """Camera Y is down; arm Y must be up (negated)."""
        _, ay, _ = cam_to_arm(0, 0.10, 0.30)
        self.assertAlmostEqual(ay, -0.10, places=6)

    def test_z_offset(self):
        """Camera Z reduced by CAMERA_OFFSET_Z_M (0.20 m)."""
        _, _, az = cam_to_arm(0, 0, 0.40)
        self.assertAlmostEqual(az, 0.20, places=6)

    def test_x_passthrough(self):
        """X passes through with CAMERA_OFFSET_X_M (0.0 m default)."""
        ax, _, _ = cam_to_arm(0.05, 0, 0.30)
        self.assertAlmostEqual(ax, 0.05, places=6)

    def test_zero_input(self):
        """Zero camera position maps to (0, 0, -0.20) in arm frame."""
        ax, ay, az = cam_to_arm(0, 0, 0)
        self.assertAlmostEqual(ax,  0.00, places=6)
        self.assertAlmostEqual(ay,  0.00, places=6)
        self.assertAlmostEqual(az, -0.20, places=6)


class TestSolveIK(unittest.TestCase):
    """Inverse kinematics solver."""

    TARGETS_REACHABLE = [
        (0.00, 0.05, 0.20),   # directly in front, slight height
        (0.10, 0.05, 0.15),   # right and forward
        (-0.08, 0.03, 0.18),  # left
        (0.00, 0.10, 0.20),   # higher up
    ]

    TARGETS_UNREACHABLE = [
        # reach = sqrt(0² + 0.50²) = 0.50 m > reach_max 0.280 m
        (0.00, 0.05,  0.50),
        # reach = sqrt(0.30² + 0.30²) ≈ 0.424 m > reach_max 0.280 m
        (0.30, 0.05,  0.30),
        # dist from shoulder ≈ 0.60 m > reach_max 0.280 m
        (0.50, 0.05,  0.50),
        # reach ≈ 0.001 m < reach_min 0.050 m
        (0.00, 0.05,  0.001),
    ]

    def test_reachable_targets_return_dict(self):
        """Reachable targets must return a dict with all four joints."""
        for target in self.TARGETS_REACHABLE:
            with self.subTest(target=target):
                result = solve_ik(*target)
                self.assertIsNotNone(result, f"Expected reachable: {target}")
                for joint in ("base", "shoulder", "elbow", "wrist"):
                    self.assertIn(joint, result)

    def test_unreachable_targets_return_none(self):
        """Targets outside workspace must return None."""
        for target in self.TARGETS_UNREACHABLE:
            with self.subTest(target=target):
                result = solve_ik(*target)
                self.assertIsNone(result, f"Expected unreachable: {target}")

    def test_angles_in_servo_range(self):
        """All returned angles must be within [0, 180]."""
        for target in self.TARGETS_REACHABLE:
            result = solve_ik(*target)
            if result:
                for joint, angle in result.items():
                    with self.subTest(target=target, joint=joint):
                        self.assertGreaterEqual(angle, 0.0,
                            f"{joint} angle {angle:.1f}° below 0°")
                        self.assertLessEqual(angle, 180.0,
                            f"{joint} angle {angle:.1f}° above 180°")

    def test_forward_kinematics_roundtrip(self):
        """FK(IK(target)) should be within 5 mm of the original target."""
        for target in self.TARGETS_REACHABLE:
            angles = solve_ik(*target)
            if angles is None:
                continue
            fk = forward_kinematics(angles["base"], angles["shoulder"], angles["elbow"])
            for i, (t, f) in enumerate(zip(target, fk)):
                with self.subTest(target=target, axis=["x","y","z"][i]):
                    self.assertAlmostEqual(t, f, delta=0.005,
                        msg=f"FK roundtrip error on {'xyz'[i]}: "
                            f"target={t:.4f}, got={f:.4f}")

    def test_base_centre_for_straight_forward(self):
        """Target directly forward (x=0) should give base angle ≈ 90°."""
        result = solve_ik(0.0, 0.05, 0.20)
        self.assertIsNotNone(result)
        self.assertAlmostEqual(result["base"], 90.0, delta=1.0)

    def test_elbow_up_vs_down(self):
        """Elbow-up and elbow-down solutions must differ in shoulder/elbow angles."""
        target = (0.0, 0.05, 0.18)
        up   = solve_ik(*target, elbow_up=True)
        down = solve_ik(*target, elbow_up=False)
        if up and down:
            # The two configurations should produce different arm shapes
            self.assertFalse(
                abs(up["shoulder"] - down["shoulder"]) < 0.1 and
                abs(up["elbow"]    - down["elbow"])    < 0.1,
                "Elbow-up and elbow-down produced identical angles"
            )


class TestInterpolateAngles(unittest.TestCase):
    """Velocity-limited angle interpolation."""

    def test_steps_toward_target(self):
        """Each call should move angles closer to target."""
        curr = {"base": 90.0, "shoulder": 90.0, "elbow": 90.0, "wrist": 90.0}
        tgt  = {"base": 110.0, "shoulder": 70.0, "elbow": 60.0, "wrist": 90.0}
        nxt  = interpolate_angles(curr, tgt, max_step=5.0)
        self.assertAlmostEqual(nxt["base"],     95.0)
        self.assertAlmostEqual(nxt["shoulder"], 85.0)
        self.assertAlmostEqual(nxt["elbow"],    85.0)
        self.assertAlmostEqual(nxt["wrist"],    90.0)

    def test_clamps_at_target(self):
        """Should not overshoot the target."""
        curr = {"base": 88.0}
        tgt  = {"base": 90.0}
        nxt  = interpolate_angles(curr, tgt, max_step=5.0)
        self.assertAlmostEqual(nxt["base"], 90.0)

    def test_already_at_target(self):
        """If already at target, no change should occur."""
        curr = {"base": 90.0, "shoulder": 75.0}
        tgt  = {"base": 90.0, "shoulder": 75.0}
        nxt  = interpolate_angles(curr, tgt, max_step=5.0)
        self.assertAlmostEqual(nxt["base"],     90.0)
        self.assertAlmostEqual(nxt["shoulder"], 75.0)

    def test_angles_stay_in_range(self):
        """Interpolated angles must stay within [0, 180]."""
        curr = {"base": 2.0}
        tgt  = {"base": 0.0}
        nxt  = interpolate_angles(curr, tgt, max_step=10.0)
        self.assertGreaterEqual(nxt["base"], 0.0)
        self.assertLessEqual(nxt["base"], 180.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
