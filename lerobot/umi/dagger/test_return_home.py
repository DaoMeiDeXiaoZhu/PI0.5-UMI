"""External home lifecycle with fake processes and SDK; never move hardware."""
import contextlib
import io
import json
import queue
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np

from hardware import Robot
from record import PedalInput
from return_home import run_home


class Process:
    pid = 12345

    def __init__(self, code=None):
        self.returncode = code

    def poll(self):
        return self.returncode

    def wait(self, timeout=None):
        self.returncode = -15
        return self.returncode


class ReturnHomeTests(unittest.TestCase):
    def test_existing_connection_home_never_disconnects_and_limits_joint_steps(self):
        robot = Robot.__new__(Robot)
        robot.kinematics = SimpleNamespace(joint_limits={
            'lower': np.full(7, -np.pi), 'upper': np.full(7, np.pi)})
        robot.cfg = {'return_home': {'tolerance_deg': .01}}
        robot.servo = 20
        position = np.zeros(7)
        sent, calls = [], []
        def send(fd, q):
            position[:] = q
            sent.append(np.array(q))
        robot.sdk = SimpleNamespace(set_servoJ_pos=send)
        robot.checked = lambda fn, *args: fn(*args)
        robot.query = lambda: (position.copy(), np.eye(4))
        robot.pause = lambda: calls.append('pause')
        robot.enable = lambda mode: calls.append(('enable', mode))
        with patch('hardware.time.sleep'):
            robot.home_on_existing_connection(np.ones(7)*2, 90, lambda: False)
        self.assertEqual(calls, ['pause', ('enable', 'home'), 'pause'])
        np.testing.assert_allclose(position, 2)
        self.assertLessEqual(np.abs(np.diff(np.vstack([np.zeros(7), *sent]), axis=0)).max(), .2)

    def test_existing_home_send_failure_stops_stream(self):
        robot = Robot.__new__(Robot)
        robot.kinematics = SimpleNamespace(joint_limits={
            'lower': np.full(7, -np.pi), 'upper': np.full(7, np.pi)})
        robot.cfg = {'return_home': {'tolerance_deg': .01}}
        robot.servo = 20
        robot.query = lambda: (np.zeros(7), np.eye(4))
        robot.sdk = SimpleNamespace(set_servoJ_pos=lambda *args: None)
        robot.checked = lambda *args: (_ for _ in ()).throw(RuntimeError('send failed'))
        robot.pause = unittest.mock.Mock()
        robot.enable = lambda mode: None
        with self.assertRaisesRegex(RuntimeError, 'send failed'):
            robot.home_on_existing_connection(np.ones(7), 90, lambda: False)
        self.assertEqual(robot.pause.call_count, 2)

    def test_script_failure_is_not_reported_as_home_success(self):
        process = Process(1)
        with patch('return_home.subprocess.Popen', return_value=process), \
                patch('return_home.os.killpg') as kill:
            with self.assertRaisesRegex(RuntimeError, '退出码 1'):
                run_home(['fake-only'], 90, lambda: False)
            kill.assert_not_called()

    def test_lost_pedal_stops_entire_conda_process_group_before_return(self):
        process = Process()
        with patch('return_home.subprocess.Popen', return_value=process) as launch, \
                patch('return_home.os.killpg') as kill:
            with self.assertRaisesRegex(RuntimeError, '踏板连接丢失'):
                run_home(['fake-only'], 90, lambda: True)
            launch.assert_called_once_with(['fake-only'], start_new_session=True)
            kill.assert_called_once()
            self.assertEqual(kill.call_args.args[0], process.pid)
            self.assertIsNotNone(process.poll())

    def test_release_all_sdk_channels_then_reconnect_read_only(self):
        calls = []
        robot = Robot.__new__(Robot)
        robot.ctrl, robot.servo, robot.servo_open = 10, 20, True
        robot.cfg = {'robot_ip': 'fake-only'}
        robot.sdk = SimpleNamespace(SUCCESS=0,
            close_servoJ=lambda fd: calls.append(('close', fd)),
            disconnect_robot=lambda fd: calls.append(('disconnect', fd)),
            connect_robot=lambda ip, port: calls.append(('connect', ip, port)) or 30)
        robot.release_for_return_home()
        self.assertEqual(calls, [('close', 20), ('disconnect', 20), ('disconnect', 10)])
        self.assertIsNone(robot.ctrl)
        self.assertIsNone(robot.servo)
        robot.reconnect_query()
        self.assertEqual(calls[-1], ('connect', 'fake-only', '6001'))
        self.assertEqual(robot.ctrl, 30)
        self.assertFalse(robot.servo_open)

    def test_press_started_before_home_completion_is_not_replayed_after_release(self):
        reader = PedalInput.__new__(PedalInput)
        reader.events = queue.Queue()
        reader.ignore_inputs, reader.ignore_before = False, 10.
        reader.calibrate, reader.learned, reader.error = False, None, None
        reader.ready, reader.stopped = threading.Event(), threading.Event()
        reader.stopped.set()
        events = [dict(event='action', action='toggle_model', clicks=1, chord=[28], pressed_at=9.),
                  dict(event='down', pressed_at=11.),
                  dict(event='action', action='toggle_model', clicks=1, chord=[28], pressed_at=11.)]
        reader.process = SimpleNamespace(stdout=io.StringIO('\n'.join(json.dumps(e) for e in events)))
        with contextlib.redirect_stdout(io.StringIO()):
            reader._read()
        self.assertEqual(list(reader.events.queue), ['@pedal:down', '@pedal:toggle_model'])


if __name__ == '__main__':
    unittest.main()
