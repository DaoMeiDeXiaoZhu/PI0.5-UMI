"""Actual legacy worker code, with fake SDK/kinematics and deterministic gates."""
import json
import queue
import sys
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from core import CAMERAS, pose_matrix
from original_teleop import OriginalTeleop

BASE = Path(__file__).resolve().parents[1] / '22.07/TCB_SDK/example'
sys.path.insert(0, str(BASE))
import TL_arm_control_teleop_node as legacy


class Kinematics:
    joint_limits = {'lower': np.full(7, -2 * np.pi), 'upper': np.full(7, 2 * np.pi)}

    def __init__(self):
        self.entered, self.release = threading.Event(), threading.Event()
        self.release.set()

    def ikine(self, target, seed):
        self.entered.set()
        self.release.wait(1.)
        return np.r_[(target[0, 3] - .3) * 1000., np.zeros(6)]

    def fkine(self, q, unit='degrees'):
        return pose_matrix([.3 + q[0] * .001, 0, .4, 0, 0, 0, 1])


class OriginalWorkerTests(unittest.TestCase):
    def setUp(self):
        self.rows, self.sent = [], []
        self.changed = threading.Condition()
        self.query_release = threading.Event()
        self.query_release.set()
        self.query_started = threading.Event()
        self.stale = False
        cfg = json.loads(Path(__file__).with_name('config.json').read_text())
        cfg['human_control']['bounded_ik'] = False  # Regression of unchanged legacy path.
        self.k = Kinematics()
        sensor = SimpleNamespace(snapshot=self.snapshot, publish_gripper=lambda angle: None)
        writer = SimpleNamespace(error=None, pending=queue.Queue(maxsize=128), append=self.append)
        self.robot = SimpleNamespace(servo_open=True, servo=1, last_sent_q=None,
            kinematics=Kinematics(), checked=self.checked, query=self.query,
            sdk=SimpleNamespace(SUCCESS=0, set_servoJ_pos=self.send))
        anchor = self.k.fkine(np.zeros(7))
        self.original_sdk = legacy.nrc
        self.runner = OriginalTeleop(self.robot, sensor, writer, cfg, 4, anchor,
            anchor, np.eye(4), np.zeros(7), legacy, self.k)

    def checked(self, function, *args):
        ret = function(*args)
        if ret not in (None, 0):
            raise RuntimeError(f'SDK failure {ret}')

    def snapshot(self, max_age):
        if self.stale:
            raise RuntimeError('stale sensor')
        return {'hand_pose': np.eye(4), 'hand': {'angle': .7, 'error': False},
                'gripper': {'angle': .8, 'error': False}, 'sensor_timestamps': {},
                'images': {k: np.zeros((4, 4, 3), np.uint8) for k in CAMERAS}}

    def query(self):
        self.query_started.set()
        self.query_release.wait(1.)
        q = np.zeros(7)
        return q, self.robot.kinematics.fkine(q)

    def append(self, row, images):
        with self.changed:
            self.rows.append(row)
            self.changed.notify_all()

    def send(self, fd, q):
        with self.changed:
            self.sent.append(q)
            self.changed.notify_all()
        return 0

    def wait_count(self, collection, count):
        with self.changed:
            self.assertTrue(self.changed.wait_for(lambda: len(collection) >= count, timeout=1.))

    def tearDown(self):
        self.query_release.set()
        self.k.release.set()
        self.runner.stop_motion()
        self.runner.join()

    def test_reuses_original_code_and_5mm_offset_without_mutating_original_module(self):
        self.assertIs(self.runner.worker_function.__code__, legacy.ArmTeleopNode._ik_worker.__code__)
        self.runner.start()
        self.wait_count(self.rows, 2)
        self.assertIs(legacy.nrc, self.original_sdk)
        self.assertAlmostEqual(self.sent[0][0], 5.)
        first, second = self.rows[:2]
        self.assertEqual(first['generation'], 4)
        self.assertAlmostEqual(first['action'][0], .005)
        self.assertAlmostEqual(second['action'][0], 0.)
        self.assertGreaterEqual(first['measurement_after_command_seconds'], 0.)

    def test_slow_observation_does_not_block_original_motion_worker(self):
        self.query_release.clear()
        self.runner.start()
        self.assertTrue(self.query_started.wait(1.))
        self.wait_count(self.sent, 3)
        self.assertEqual(self.rows, [])

    def test_budgeted_solver_runs_through_real_worker_and_records_diagnostics(self):
        from teleop_ik import BudgetedIK
        self.runner.budgeted_ik = BudgetedIK(self.k, self.runner.stopped, {})
        self.runner.context.ik_solver = self.runner.budgeted_ik
        self.runner.start()
        self.wait_count(self.rows, 2)
        self.assertAlmostEqual(self.sent[0][0], 5.)
        self.assertEqual(self.rows[0]['ik_diagnostics']['fraction'], 1.)
        self.assertEqual(self.rows[0]['ik_diagnostics']['attempts'], 1)
        self.assertIsNot(self.rows[0]['ik_diagnostics'], self.runner.budgeted_ik.stats)

    def test_cancel_during_ik_prevents_late_command_after_control_handover(self):
        self.k.release.clear()
        self.runner.start()
        self.assertTrue(self.k.entered.wait(1.))
        self.runner.stop_motion()
        self.robot.servo_open = False
        self.k.release.set()
        self.runner.join()
        self.assertEqual(self.sent, [])

    def test_stale_sensor_stops_without_any_send(self):
        self.stale = True
        self.runner.start()
        self.assertTrue(self.runner.stopped.wait(1.))
        self.assertIn('stale sensor', self.runner.error)
        self.assertEqual(self.sent, [])

    def test_slow_ik_discards_old_target_and_continues_manual_mode(self):
        self.k.release.clear()
        self.runner.start()
        self.assertTrue(self.k.entered.wait(1.))
        self.runner.context.active_packet['enqueue_monotonic'] -= 1.
        self.k.release.set()
        self.wait_count(self.rows, 2)
        self.assertEqual(self.runner.stale_skips, 1)
        self.assertIsNone(self.runner.error)
        self.assertFalse(self.runner.stopped.is_set())
        self.assertAlmostEqual(self.rows[0]['action'][0], .005)
        self.assertGreaterEqual(self.rows[0]['superseded_targets_skipped'], 1)

    def test_target_queue_keeps_newest_pose(self):
        for index in range(5):
            self.runner.pose_queue.offer({'enqueue_time': index, 'target': np.eye(4)})
        stamp, _ = self.runner.pose_queue.get(block=False)
        self.assertEqual(stamp, 4)
        self.assertEqual(self.runner.queue_replaced, 4)
        self.assertTrue(self.runner.pose_queue.empty())

    def test_discarded_target_recovers_last_sent_seed(self):
        self.robot.last_sent_q = np.arange(7.)
        self.runner.skipping_stale = True
        self.runner.legacy_error('old target')
        np.testing.assert_array_equal(self.runner.recover_seed(), self.robot.last_sent_q)
        self.assertFalse(self.runner.skipping_stale)
        self.assertIsNone(self.runner.error)

    def test_sdk_failure_still_stops_manual_mode(self):
        self.robot.sdk.set_servoJ_pos = lambda *args: -1
        self.runner.start()
        self.assertTrue(self.runner.stopped.wait(1.))
        self.assertIn('SDK failure', self.runner.error)
        self.assertEqual(self.sent, [])

    def test_robot_pause_revokes_motion_and_joins_worker_before_releasing_owner(self):
        from hardware import Robot
        self.robot.original_teleop = self.runner
        closed = []
        def close(fd):
            self.assertTrue(self.runner.stopped.is_set())
            closed.append(fd)
            return 0
        self.robot.sdk.close_servoJ = close
        self.runner.start()
        self.wait_count(self.sent, 2)
        Robot.pause(self.robot)
        count = len(self.sent)
        self.assertEqual(closed, [1])
        self.assertFalse(self.robot.servo_open)
        self.assertIsNone(self.robot.original_teleop)
        self.assertTrue(all(not thread.is_alive() for thread in self.runner.threads))
        self.assertEqual(len(self.sent), count)


if __name__ == '__main__':
    unittest.main()
