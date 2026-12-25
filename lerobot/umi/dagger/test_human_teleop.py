"""Direct teleop regression tests with fake SDK/kinematics, no robot network."""
import json
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from hardware import Robot


class TeleopTests(unittest.TestCase):
    def setUp(self):
        self.sent, self.targets, self.seeds = [], [], []
        self.result = np.r_[10., np.zeros(6)]
        self.robot = Robot.__new__(Robot)
        self.robot.cfg = json.loads(Path(__file__).with_name('config.json').read_text())
        self.robot.cfg['human_control']['mode'] = 'teleop'
        self.robot.servo_open, self.robot.servo = True, 1
        self.robot.sdk = SimpleNamespace(SUCCESS=0, set_servoJ_pos=lambda fd, q: self.sent.append(q))
        def ik(target, seed):
            self.targets.append(target.copy())
            self.seeds.append(seed.copy())
            return self.result.copy()
        def fk(q, unit='degrees'):
            pose = np.eye(4)
            pose[:3, 3] = [.3 + q[0] * .001, 0., .4]
            return pose
        self.robot.kinematics = SimpleNamespace(ikine=ik, fkine=fk,
            joint_limits={'lower': np.full(7, -np.pi), 'upper': np.full(7, np.pi)})
        self.target = np.eye(4)
        self.target[:3, 3] = [.32, 0., .4]

    def test_full_target_is_used_without_5mm_or_2degree_tracking_gate(self):
        q, pose = self.robot.send_human(self.target, np.zeros(7), 1. / 30.)
        np.testing.assert_allclose(self.targets[0], self.target)
        self.assertEqual(q[0], 10.)
        self.assertEqual(len(self.sent), 1)
        np.testing.assert_allclose(pose, self.robot.kinematics.fkine(q))
        self.assertIsNone(getattr(self.robot, 'human_controller', None))

    def test_next_ik_uses_last_sent_command_without_waiting_for_measured_position(self):
        self.robot.send_human(self.target, np.zeros(7), 1. / 30.)
        self.result[0] = 11.
        self.robot.send_human(self.target, np.zeros(7), 1. / 30.)
        self.assertEqual(self.seeds[1][0], 10.)
        self.assertEqual(len(self.sent), 2)

    def test_original_jump_guard_and_invalid_inputs_still_reject(self):
        self.result[0] = 41.
        with self.assertRaisesRegex(RuntimeError, '跳变'):
            self.robot.send_human(self.target, np.zeros(7), 1. / 30.)
        self.target[2, 3] = np.nan
        with self.assertRaisesRegex(RuntimeError, '无效'):
            self.robot.send_human(self.target, np.zeros(7), 1. / 30.)
        self.assertEqual(self.sent, [])

    def test_added_dagger_height_boundary_does_not_apply_to_manual_mode(self):
        self.target[2, 3] = .12
        self.robot.send_human(self.target, np.zeros(7), 1. / 30.)
        np.testing.assert_array_equal(self.targets[0], self.target)
        self.assertEqual(len(self.sent), 1)

    def test_sdk_failure_does_not_advance_reference(self):
        def fail(fd, q):
            return -1
        self.robot.sdk.set_servoJ_pos = fail
        with self.assertRaisesRegex(RuntimeError, 'RECEIVE_FAILED'):
            self.robot.send_human(self.target, np.zeros(7), 1. / 30.)
        self.assertIsNone(getattr(self.robot, 'last_sent_q', None))


if __name__ == '__main__':
    unittest.main()
