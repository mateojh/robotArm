"""
arm_comm.py — Serial communication with the Arduino servo controller.

Implements the text-based protocol expected by the Arduino firmware:
    • "S<id>,<angle>;"  — set one servo angle
    • "H\\n"            — move all servos to home position
    • "O\\n"            — open gripper
    • "C\\n"            — close gripper
    • "?\\n"            — ping (Arduino replies "READY")

Multiple servo commands can be batched in a single line:
    "S0,90;S1,75;S2,45;\\n"

Classes
-------
ArduinoComm
    Manages the serial port, sends angle packets, and handles gripper control.

Functions
---------
find_arduino()
    Auto-detect the Arduino's serial port on macOS/Linux.
"""

from __future__ import annotations

import glob
import time
import serial
import serial.tools.list_ports

from config import BAUD_RATE, SERIAL_TIMEOUT, SERVO_MAP, GRIPPER_OPEN_DEG, GRIPPER_CLOSE_DEG


class ArduinoComm:
    """
    Serial interface to the Arduino running the servo firmware.

    On construction the class waits for the Arduino to boot (≈ 2.5 s), then
    sends a ping to verify it is responding.

    Parameters
    ----------
    port : str
        Serial port device path, e.g. ``"/dev/tty.usbmodem14201"``.
    baud : int
        Baud rate.  Must match the Arduino firmware (default 115200).
    timeout : float
        Read timeout in seconds (default 1.0).

    Raises
    ------
    serial.SerialException
        If the port cannot be opened.

    Example
    -------
    >>> arm = ArduinoComm("/dev/tty.usbmodem14201")
    >>> arm.home()
    >>> arm.send_angles({"base": 90, "shoulder": 75, "elbow": 60, "wrist": 90})
    >>> arm.close_gripper()
    >>> arm.close()
    """

    def __init__(self, port: str, baud: int = BAUD_RATE, timeout: float = SERIAL_TIMEOUT):
        self.port = port
        self.ser  = serial.Serial(port, baud, timeout=timeout)

        # Wait for Arduino to complete its reset cycle
        time.sleep(2.5)
        self.ser.flushInput()

        # Handshake
        self.ser.write(b"?\n")
        reply = self.ser.readline().decode(errors="ignore").strip()
        if "READY" not in reply:
            print(f"[Serial] Warning: expected READY, got '{reply}' — continuing anyway.")
        else:
            print(f"[Serial] Arduino READY on {port}")

    # ------------------------------------------------------------------
    def send_angles(self, angle_dict: dict[str, float]) -> None:
        """
        Send one or more servo angle commands in a single serial packet.

        Angles outside [0, 180] are clamped before sending to protect servos.
        The command format is ``"S<id>,<angle>;"`` repeated and terminated
        with a newline, e.g. ``"S0,90;S1,75;\\n"``.

        Parameters
        ----------
        angle_dict : dict[str, float]
            Mapping of joint name to target angle (degrees).  Keys must be
            present in ``SERVO_MAP`` (``"base"``, ``"shoulder"``, ``"elbow"``,
            ``"wrist"``, ``"gripper"``).

        Example
        -------
        >>> arm.send_angles({"base": 90, "shoulder": 80, "elbow": 45, "wrist": 90})
        """
        parts = [
            f"S{SERVO_MAP[k]},{int(max(0, min(180, round(v))))}"
            for k, v in angle_dict.items()
            if k in SERVO_MAP
        ]
        if parts:
            packet = ";".join(parts) + ";\n"
            self.ser.write(packet.encode())

    # ------------------------------------------------------------------
    def send_raw_angles(self, servo_id_to_angle: dict[int, float]) -> None:
        """
        Send servo commands by numeric servo ID rather than joint name.

        Parameters
        ----------
        servo_id_to_angle : dict[int, float]
            Mapping of servo channel index to angle in degrees.
        """
        parts = [
            f"S{sid},{int(max(0, min(180, round(ang))))}"
            for sid, ang in servo_id_to_angle.items()
        ]
        if parts:
            self.ser.write((";".join(parts) + ";\n").encode())

    # ------------------------------------------------------------------
    def home(self) -> None:
        """
        Command the arm to its home/rest position.

        The Arduino firmware interprets ``"H\\n"`` by moving all servos to
        predefined home angles (typically all at 90°).
        """
        self.ser.write(b"H\n")

    # ------------------------------------------------------------------
    def open_gripper(self) -> None:
        """
        Open the gripper to ``GRIPPER_OPEN_DEG`` (default 160°).

        Sends ``"O\\n"`` to the Arduino.
        """
        self.ser.write(b"O\n")

    # ------------------------------------------------------------------
    def close_gripper(self) -> None:
        """
        Close the gripper to ``GRIPPER_CLOSE_DEG`` (default 60°).

        Sends ``"C\\n"`` to the Arduino.
        """
        self.ser.write(b"C\n")

    # ------------------------------------------------------------------
    def set_gripper(self, angle_deg: float) -> None:
        """
        Set the gripper to an arbitrary angle.

        Parameters
        ----------
        angle_deg : float
            Target angle in degrees, clamped to [0, 180].
        """
        sid = SERVO_MAP["gripper"]
        self.send_raw_angles({sid: angle_deg})

    # ------------------------------------------------------------------
    def close(self) -> None:
        """Close the serial port and release the OS file handle."""
        self.ser.close()


# ---------------------------------------------------------------------------
# Port auto-detection
# ---------------------------------------------------------------------------

def find_arduino() -> str | None:
    """
    Scan available serial ports and return the most likely Arduino port.

    Checks port descriptions for known Arduino / USB-serial chip strings,
    then falls back to macOS-style tty device name patterns.

    Returns
    -------
    str
        Device path (e.g. ``"/dev/tty.usbmodem14201"``).
    None
        If no Arduino-like port is found.

    Example
    -------
    >>> port = find_arduino()
    >>> if port:
    ...     arm = ArduinoComm(port)
    """
    # Match by description or manufacturer string
    keywords = ("Arduino", "CH340", "CP210", "SLAB", "Genuino", "FT232")
    for p in serial.tools.list_ports.comports():
        desc = (p.description or "") + (p.manufacturer or "")
        if any(k in desc for k in keywords):
            return p.device

    # macOS fallback: tty device name patterns for common USB-serial chips
    candidates = (
        glob.glob("/dev/tty.usbmodem*")
        + glob.glob("/dev/tty.usbserial*")
        + glob.glob("/dev/tty.SLAB*")
    )
    return candidates[0] if candidates else None
