"""
tests/test_arm_comm.py — Unit tests for ArduinoComm and find_arduino().

Uses a mock serial port so no physical Arduino is needed.

Run with:
    python -m pytest tests/ -v
    python tests/test_arm_comm.py
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import unittest
from unittest.mock import patch, MagicMock

import arm_comm as arm_module
from arm_comm import ArduinoComm, find_arduino


# ---------------------------------------------------------------------------
# Mock serial.Serial
# ---------------------------------------------------------------------------

def make_mock_serial(ready_reply: bytes = b"READY\n"):
    """Return a MagicMock that behaves like serial.Serial."""
    mock = MagicMock()
    mock.readline.return_value = ready_reply
    mock.isOpen.return_value = True
    return mock


# ---------------------------------------------------------------------------
# Tests: ArduinoComm construction
# ---------------------------------------------------------------------------

class TestArduinoCommInit(unittest.TestCase):

    @patch("arm_comm.serial.Serial")
    @patch("arm_comm.time.sleep")
    def test_init_sends_ping(self, mock_sleep, mock_serial_cls):
        """Constructor must send '?\n' handshake."""
        mock_ser = make_mock_serial()
        mock_serial_cls.return_value = mock_ser

        ArduinoComm("/dev/fake", baud=115200)

        mock_ser.write.assert_any_call(b"?\n")

    @patch("arm_comm.serial.Serial")
    @patch("arm_comm.time.sleep")
    def test_init_flushes_input(self, mock_sleep, mock_serial_cls):
        """Constructor must flush the input buffer after boot delay."""
        mock_ser = make_mock_serial()
        mock_serial_cls.return_value = mock_ser

        ArduinoComm("/dev/fake")

        mock_ser.flushInput.assert_called_once()

    @patch("arm_comm.serial.Serial")
    @patch("arm_comm.time.sleep")
    def test_init_no_exception_on_non_ready(self, mock_sleep, mock_serial_cls):
        """Constructor must not raise even if READY reply is missing."""
        mock_ser = make_mock_serial(ready_reply=b"UNKNOWN\n")
        mock_serial_cls.return_value = mock_ser

        try:
            ArduinoComm("/dev/fake")
        except Exception as e:
            self.fail(f"ArduinoComm raised unexpectedly: {e}")


# ---------------------------------------------------------------------------
# Tests: send_angles
# ---------------------------------------------------------------------------

class TestSendAngles(unittest.TestCase):

    @patch("arm_comm.serial.Serial")
    @patch("arm_comm.time.sleep")
    def setUp(self, mock_sleep, mock_serial_cls):
        self.mock_ser = make_mock_serial()
        mock_serial_cls.return_value = self.mock_ser
        self.arm = ArduinoComm("/dev/fake")
        self.mock_ser.reset_mock()   # clear init calls

    def test_single_servo_packet(self):
        """Single joint must produce correct packet format."""
        self.arm.send_angles({"base": 90.0})
        self.mock_ser.write.assert_called_once_with(b"S0,90;\n")

    def test_multi_servo_packet(self):
        """Multiple joints must all appear in the packet."""
        self.arm.send_angles({"base": 90, "shoulder": 75, "elbow": 60})
        call_arg = self.mock_ser.write.call_args[0][0].decode()
        self.assertIn("S0,90", call_arg)
        self.assertIn("S1,75", call_arg)
        self.assertIn("S2,60", call_arg)
        self.assertTrue(call_arg.endswith(";\n"))

    def test_angle_clamped_above_180(self):
        """Angle > 180 must be clamped to 180."""
        self.arm.send_angles({"base": 250.0})
        call_arg = self.mock_ser.write.call_args[0][0].decode()
        self.assertIn("S0,180", call_arg)

    def test_angle_clamped_below_0(self):
        """Negative angle must be clamped to 0."""
        self.arm.send_angles({"base": -45.0})
        call_arg = self.mock_ser.write.call_args[0][0].decode()
        self.assertIn("S0,0", call_arg)

    def test_unknown_joint_ignored(self):
        """Unknown joint names must be silently ignored."""
        self.arm.send_angles({"base": 90, "unknown_joint": 45})
        call_arg = self.mock_ser.write.call_args[0][0].decode()
        self.assertIn("S0,90", call_arg)
        self.assertNotIn("unknown", call_arg)

    def test_empty_dict_sends_nothing(self):
        """Empty angle dict must not send anything."""
        self.arm.send_angles({})
        self.mock_ser.write.assert_not_called()


# ---------------------------------------------------------------------------
# Tests: gripper and home commands
# ---------------------------------------------------------------------------

class TestArmCommCommands(unittest.TestCase):

    @patch("arm_comm.serial.Serial")
    @patch("arm_comm.time.sleep")
    def setUp(self, mock_sleep, mock_serial_cls):
        self.mock_ser = make_mock_serial()
        mock_serial_cls.return_value = self.mock_ser
        self.arm = ArduinoComm("/dev/fake")
        self.mock_ser.reset_mock()

    def test_home_sends_H(self):
        self.arm.home()
        self.mock_ser.write.assert_called_with(b"H\n")

    def test_open_gripper_sends_O(self):
        self.arm.open_gripper()
        self.mock_ser.write.assert_called_with(b"O\n")

    def test_close_gripper_sends_C(self):
        self.arm.close_gripper()
        self.mock_ser.write.assert_called_with(b"C\n")

    def test_close_closes_serial(self):
        self.arm.close()
        self.mock_ser.close.assert_called_once()


# ---------------------------------------------------------------------------
# Tests: find_arduino
# ---------------------------------------------------------------------------

class TestFindArduino(unittest.TestCase):

    @patch("arm_comm.serial.tools.list_ports.comports")
    def test_finds_by_description(self, mock_comports):
        """Should find Arduino by description keyword."""
        port = MagicMock()
        port.description  = "Arduino Uno"
        port.manufacturer = ""
        port.device       = "/dev/tty.usbmodem1234"
        mock_comports.return_value = [port]

        result = find_arduino()
        self.assertEqual(result, "/dev/tty.usbmodem1234")

    @patch("arm_comm.serial.tools.list_ports.comports")
    def test_finds_by_manufacturer(self, mock_comports):
        """Should find CH340-based Arduino by manufacturer."""
        port = MagicMock()
        port.description  = "USB Serial"
        port.manufacturer = "wch.cn (CH340)"
        port.device       = "/dev/tty.usbserial-0001"
        mock_comports.return_value = [port]

        result = find_arduino()
        self.assertEqual(result, "/dev/tty.usbserial-0001")

    @patch("arm_comm.serial.tools.list_ports.comports")
    @patch("arm_comm.glob.glob")
    def test_returns_none_when_not_found(self, mock_glob, mock_comports):
        """Returns None if no Arduino-like port exists."""
        mock_comports.return_value = []
        mock_glob.return_value = []

        result = find_arduino()
        self.assertIsNone(result)


if __name__ == "__main__":
    unittest.main(verbosity=2)
