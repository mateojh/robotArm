"""
state_machine.py — Pick-and-place state machine for the robotic arm.

Implements a finite state machine (FSM) that drives the arm through the
full pick-and-place sequence: searching for a block, approaching it,
descending, gripping, lifting, and placing.

State Diagram
-------------
            ┌─────────────────────────────────────────────────┐
            │                     RESET                       │
            └──────────────────────┬──────────────────────────┘
                                   │
                                   ▼
    ┌──────────────┐  block found  ┌──────────────┐
    │    SEARCH    │──────────────►│   APPROACH   │
    └──────────────┘               └──────┬───────┘
           ▲  block lost                  │ elapsed > 2 s
           │                             ▼
           │                    ┌──────────────────┐
           └──────── block lost ─│    DESCEND       │
                                 └────────┬─────────┘
                                          │ elapsed > 1.5 s
                                          ▼
                                 ┌──────────────────┐
                                 │      GRIP        │
                                 └────────┬─────────┘
                                          │ elapsed > 1 s
                                          ▼
                                 ┌──────────────────┐
                                 │      LIFT        │
                                 └────────┬─────────┘
                                          │ elapsed > 2 s
                                          ▼
                                 ┌──────────────────┐
                                 │      PLACE       │  (placeholder — extend as needed)
                                 └────────┬─────────┘
                                          │ elapsed > 1.5 s
                                          ▼
                                 ┌──────────────────┐
                                 │      DONE        │◄── Space key → RESET
                                 └──────────────────┘

Classes
-------
PickStateMachine
    Drives the arm FSM.  Call ``update(block_pos_m)`` each control loop
    iteration with the current block position (or None if not visible).
"""

from __future__ import annotations

import time
from typing import Optional

from config import SERVO_MAP, MAX_SERVO_STEP_DEG
from kinematics import solve_ik, interpolate_angles


# Home position angles (servos at rest, gripper open)
_HOME_ANGLES: dict[str, float] = {
    "base": 90.0, "shoulder": 90.0, "elbow": 90.0, "wrist": 90.0,
}

# Fixed lift destination (above the arm, safe carry position)
_LIFT_TARGET_M = (0.0, 0.15, 0.20)   # (x, y, z) in arm frame (metres)


class PickStateMachine:
    """
    Finite state machine that sequences the pick-and-place operation.

    Parameters
    ----------
    arm_comm : ArduinoComm
        Open serial connection to the Arduino.

    Attributes
    ----------
    state : str
        Current FSM state name.
    """

    STATES = ("SEARCH", "APPROACH", "DESCEND", "GRIP", "LIFT", "PLACE", "DONE")

    def __init__(self, arm_comm) -> None:
        self.arm   = arm_comm
        self.state = "SEARCH"
        self._t0   = time.time()
        # Smoothed current servo angles (for velocity-limited motion)
        self._current_angles: dict[str, float] = dict(_HOME_ANGLES)
        self._last_send_time = 0.0

    # ------------------------------------------------------------------
    def update(
        self,
        block_pos_m: Optional[tuple[float, float, float]],
    ) -> str:
        """
        Advance the FSM by one control-loop tick.

        Should be called every frame (~16 ms at 60 fps).  Reads the current
        block position, decides what action to take, and sends servo commands
        to the Arduino.

        Parameters
        ----------
        block_pos_m : tuple[float, float, float] or None
            (x, y, z) block position in arm base frame (metres) as returned
            by ``kinematics.cam_to_arm()``, or None if the block is not visible.

        Returns
        -------
        str
            Human-readable status string for the HUD.
        """
        elapsed = time.time() - self._t0

        if self.state == "SEARCH":
            return self._state_search(block_pos_m)

        elif self.state == "APPROACH":
            return self._state_approach(block_pos_m, elapsed)

        elif self.state == "DESCEND":
            return self._state_descend(block_pos_m, elapsed)

        elif self.state == "GRIP":
            return self._state_grip(elapsed)

        elif self.state == "LIFT":
            return self._state_lift(elapsed)

        elif self.state == "PLACE":
            return self._state_place(elapsed)

        elif self.state == "DONE":
            return "Pick complete.  Press [Space] to reset."

        return ""

    # ------------------------------------------------------------------
    # State handlers
    # ------------------------------------------------------------------

    def _state_search(self, block_pos_m) -> str:
        if block_pos_m:
            self._transition("APPROACH")
        return "Scanning for block..."

    def _state_approach(self, block_pos_m, elapsed) -> str:
        if not block_pos_m:
            self._transition("SEARCH")
            return "Block lost — resuming search."
        ax, ay, az = block_pos_m
        # Approach 8 cm above the block (above target)
        above = solve_ik(ax, ay + 0.08, az)
        if above:
            self._smooth_send(above)
        if elapsed > 2.0:
            self._transition("DESCEND")
        return f"Approaching block  ({ax*100:.0f}, {ay*100:.0f}, {az*100:.0f}) cm"

    def _state_descend(self, block_pos_m, elapsed) -> str:
        if block_pos_m:
            angles = solve_ik(*block_pos_m)
            if angles:
                self._smooth_send(angles)
        if elapsed > 1.5:
            self._transition("GRIP")
        return "Descending to block..."

    def _state_grip(self, elapsed) -> str:
        self.arm.close_gripper()
        if elapsed > 1.0:
            self._transition("LIFT")
        return "Gripping block..."

    def _state_lift(self, elapsed) -> str:
        angles = solve_ik(*_LIFT_TARGET_M)
        if angles:
            self._smooth_send(angles)
        if elapsed > 2.0:
            self._transition("DONE")
        return "Lifting block!"

    def _state_place(self, elapsed) -> str:
        # Placeholder — extend to move to a drop zone
        if elapsed > 1.5:
            self._transition("DONE")
        return "Placing block..."

    # ------------------------------------------------------------------
    def reset(self) -> None:
        """
        Reset the FSM to SEARCH state and return the arm to home position.

        Call this when the user presses the Space key or after a failed pick.
        Opens the gripper and homes the arm before re-entering the search loop.
        """
        self.arm.open_gripper()
        self.arm.home()
        self.state = "SEARCH"
        self._t0   = time.time()
        self._current_angles = dict(_HOME_ANGLES)
        print("[FSM] Reset → SEARCH")

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _transition(self, new_state: str) -> None:
        """Log and execute a state transition, resetting the state timer."""
        print(f"[FSM] {self.state} → {new_state}")
        self.state = new_state
        self._t0   = time.time()

    def _smooth_send(self, target: dict[str, float]) -> None:
        """
        Step servo angles toward ``target`` by at most MAX_SERVO_STEP_DEG
        per axis, then transmit the interpolated command — throttled to 10 Hz
        to avoid flooding the Arduino serial buffer.
        """
        self._current_angles = interpolate_angles(
            self._current_angles, target, MAX_SERVO_STEP_DEG
        )
        now = time.time()
        if now - self._last_send_time >= 0.10:   # 10 Hz max
            self.arm.send_angles({
                k: v for k, v in self._current_angles.items()
                if k in SERVO_MAP
            })
            self._last_send_time = now
