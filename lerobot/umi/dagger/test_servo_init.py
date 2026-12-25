"""Controller-state transitions against a fake SDK; never connects to hardware."""
import contextlib
import ctypes
import io
import json
import unittest
from pathlib import Path
from unittest.mock import patch

from hardware import Robot


class SDK:
    SUCCESS = 0
    def __init__(self, state=3, mode=2):
        self.state, self.mode = state, mode
        self.calls = []
        self.open_result = 0
        self.power_result = 0
        self.servo_limits = []

    def get_servo_state_c(self, fd, output):
        ctypes.cast(output, ctypes.POINTER(ctypes.c_int))[0] = self.state
        return 0

    def get_current_mode_c(self, fd, output):
        ctypes.cast(output, ctypes.POINTER(ctypes.c_int))[0] = self.mode
        return 0

    def connect_robot(self, ip, port):
        self.calls.append(('connect', port))
        return 20

    def disconnect_robot(self, fd):
        self.calls.append(('disconnect', fd))

    def set_servo_state(self, fd, state):
        self.calls.append(('ready', state))
        if self.state != 0:
            return -4
        self.state = state
        return 0

    def set_current_mode(self, fd, mode):
        self.calls.append(('mode', mode))
        self.mode = mode
        return 0

    def set_speed(self, fd, speed):
        self.calls.append(('speed', speed))
        return 0

    def set_servo_poweron(self, fd):
        self.calls.append(('poweron', fd))
        if not self.power_result:
            self.state = 3
        return self.power_result

    def open_servoJ(self, fd, *limits):
        self.calls.append(('open', fd))
        self.servo_limits.append(limits)
        return self.open_result

    def close_servoJ(self, fd):
        self.calls.append(('close', fd))
        return 0


class ServoInitializationTests(unittest.TestCase):
    def make_robot(self, state=3, mode=2):
        self.sdk = SDK(state, mode)
        robot = Robot.__new__(Robot)
        robot.sdk = self.sdk
        robot.status_api = self.sdk
        robot.ctrl, robot.servo, robot.servo_open = 10, None, False
        robot.cfg = {'robot_ip': 'fake-only'}
        return robot

    def enable(self, robot):
        with contextlib.redirect_stdout(io.StringIO()):
            robot.enable()

    def test_running_robot_does_not_repeat_ready_or_poweron(self):
        robot = self.make_robot()
        self.enable(robot)
        self.assertTrue(robot.servo_open)
        self.assertNotIn('ready', [name for name, _ in self.sdk.calls])
        self.assertNotIn('poweron', [name for name, _ in self.sdk.calls])

    def test_stopped_robot_transitions_through_ready_and_poweron(self):
        robot = self.make_robot(state=0)
        self.enable(robot)
        names = [name for name, _ in self.sdk.calls]
        self.assertLess(names.index('ready'), names.index('poweron'))
        self.assertLess(names.index('poweron'), names.index('open'))
        self.assertEqual(self.sdk.state, 3)

    def test_ready_robot_does_not_send_rejected_redundant_ready(self):
        robot = self.make_robot(state=1)
        self.enable(robot)
        self.assertNotIn('ready', [name for name, _ in self.sdk.calls])
        self.assertIn('poweron', [name for name, _ in self.sdk.calls])

    def test_ready_remote_mode_skips_ready_but_confirms_running_mode_before_poweron(self):
        robot = self.make_robot(state=1, mode=1)
        self.enable(robot)
        names = [name for name, _ in self.sdk.calls]
        self.assertNotIn('ready', names)
        self.assertLess(names.index('mode'), names.index('poweron'))
        self.assertLess(names.index('poweron'), names.index('open'))
        self.assertTrue(robot.servo_open)

    def test_already_running_mode_is_not_repeated_in_ready_state(self):
        robot = self.make_robot(state=1, mode=2)
        self.enable(robot)
        self.assertNotIn('mode', [name for name, _ in self.sdk.calls])

    def test_mode_confirmation_precedes_poweron(self):
        robot = self.make_robot(state=1, mode=1)
        original = self.sdk.get_current_mode_c
        seen = []
        def read_mode(fd, output):
            seen.append(self.sdk.mode)
            return original(fd, output)
        self.sdk.get_current_mode_c = read_mode
        self.enable(robot)
        self.assertIn(2, seen)
        self.assertTrue(robot.servo_open)

    def test_mode_failure_never_requests_poweron_or_opens_servo(self):
        robot = self.make_robot(state=1, mode=1)
        with patch.object(robot, 'wait_controller_mode', side_effect=RuntimeError('mode timeout')):
            with self.assertRaisesRegex(RuntimeError, 'mode timeout'):
                self.enable(robot)
        names = [name for name, _ in self.sdk.calls]
        self.assertNotIn('poweron', names)
        self.assertNotIn('open', names)

    def test_missing_poweron_response_continues_after_stable_readback_without_retry(self):
        robot = self.make_robot(state=1, mode=1)
        def ambiguous_poweron(fd):
            self.sdk.calls.append(('poweron', fd))
            self.sdk.state = 3
            return -1
        self.sdk.set_servo_poweron = ambiguous_poweron
        with patch('hardware.time.sleep'):
            self.enable(robot)
        names = [name for name, _ in self.sdk.calls]
        self.assertEqual(names.count('poweron'), 1)
        self.assertEqual(names.count('open'), 1)
        self.assertTrue(robot.servo_open)

    def test_ambiguous_poweron_without_confirmed_state_never_opens_servo(self):
        robot = self.make_robot(state=1, mode=2)
        self.sdk.power_result = -1
        with patch.object(robot, 'wait_servo_state'), patch.object(robot, 'wait_controller_mode'), \
                patch('hardware.time.sleep'), patch('hardware.time.monotonic', side_effect=[0., 4.]):
            with self.assertRaisesRegex(RuntimeError, 'readback not confirmed'):
                self.enable(robot)
        self.assertEqual([n for n, _ in self.sdk.calls].count('poweron'), 1)
        self.assertNotIn('open', [n for n, _ in self.sdk.calls])

    def test_transient_powered_readback_is_not_enough_to_open_servo(self):
        robot = self.make_robot(state=1, mode=2)
        def ambiguous(fd):
            self.sdk.calls.append(('poweron', fd))
            return -6
        self.sdk.set_servo_poweron = ambiguous
        with patch.object(robot, 'controller_status', side_effect=[(1,2), (3,2), (1,2), (1,2)]), \
                patch.object(robot, 'wait_servo_state'), patch.object(robot, 'wait_controller_mode'), \
                patch('hardware.time.sleep'), \
                patch('hardware.time.monotonic', side_effect=[0., .1, 4.]):
            with self.assertRaisesRegex(RuntimeError, 'readback not confirmed'):
                self.enable(robot)
        self.assertNotIn('open', [n for n, _ in self.sdk.calls])

    def test_ambiguous_poweron_alarm_or_wrong_mode_still_stops(self):
        for status in ((2,2), (3,0)):
            with self.subTest(status=status):
                robot = self.make_robot(state=1, mode=2)
                self.sdk.power_result = -1
                # Initial enable read, confirmation read, diagnostic read.
                with patch.object(robot, 'controller_status', side_effect=[(1,2), status, status]), \
                        patch.object(robot, 'wait_servo_state'), patch.object(robot, 'wait_controller_mode'):
                    with self.assertRaises(RuntimeError):
                        self.enable(robot)
                self.assertNotIn('open', [n for n, _ in self.sdk.calls])

    def test_alarm_does_not_clear_faults_power_on_or_open_a_command_connection(self):
        robot = self.make_robot(state=2)
        with self.assertRaisesRegex(RuntimeError, '报警状态'):
            self.enable(robot)
        self.assertEqual(self.sdk.calls, [])
        self.assertFalse(robot.servo_open)

    def test_running_teach_mode_is_not_forcibly_switched(self):
        robot = self.make_robot(state=3, mode=0)
        with self.assertRaisesRegex(RuntimeError, '当前模式=0'):
            self.enable(robot)
        self.assertEqual(self.sdk.calls, [])

    def test_pause_and_resume_do_not_repeat_power_initialization(self):
        robot = self.make_robot()
        self.enable(robot)
        robot.pause()
        self.enable(robot)
        names = [name for name, _ in self.sdk.calls]
        self.assertEqual(names.count('connect'), 1)
        self.assertEqual(names.count('open'), 2)
        self.assertNotIn('ready', names)
        self.assertNotIn('poweron', names)

    def test_sdk_rejection_is_not_ignored_and_failed_channel_is_closed(self):
        robot = self.make_robot()
        self.sdk.open_result = -4
        with self.assertRaisesRegex(RuntimeError, 'open_servoJ failed: -4'):
            self.enable(robot)
        self.assertFalse(robot.servo_open)
        self.assertIsNone(robot.servo)
        self.assertIn(('disconnect', 20), self.sdk.calls)

    def test_poweron_failure_does_not_open_servo_stream(self):
        robot = self.make_robot(state=1)
        self.sdk.power_result = -4
        with self.assertRaisesRegex(RuntimeError, 'set_servo_poweron failed: -4'):
            self.enable(robot)
        self.assertNotIn('open', [name for name, _ in self.sdk.calls])
        self.assertFalse(robot.servo_open)

    def test_human_to_model_restores_model_speed_and_all_servo_limits(self):
        robot = self.make_robot()
        robot.cfg.update(json.loads((Path(__file__).parent / 'config.json').read_text()))
        with contextlib.redirect_stdout(io.StringIO()):
            robot.enable('human')
            robot.pause()
            robot.enable('model')
        self.assertEqual(self.sdk.servo_limits[0], ([60.] * 7, [3000.] * 7, [50000.] * 7))
        self.assertEqual(self.sdk.servo_limits[1], ([60.] * 7, [3000.] * 7, [50000.] * 7))
        self.assertEqual([value for name, value in self.sdk.calls if name == 'speed'], [30, 60])
        self.assertEqual([name for name, _ in self.sdk.calls].count('close'), 1)

    def test_invalid_profile_is_rejected_before_connecting(self):
        robot = self.make_robot()
        robot.cfg['servo_profiles'] = {'human': dict(speed_percent=100, vmax=10000, amax=3000, jmax=50000)}
        with self.assertRaisesRegex(ValueError, 'Invalid servo profile'):
            robot.enable('human')
        self.assertEqual(self.sdk.calls, [])


if __name__ == '__main__':
    unittest.main()
