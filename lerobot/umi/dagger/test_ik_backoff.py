"""Bounded IK retries use fake kinematics and never open a robot connection."""
import unittest
from types import SimpleNamespace

import numpy as np

from hardware import Robot


class IKBackoffTests(unittest.TestCase):
    def make_robot(self, solve):
        self.sent, self.targets, self.seeds = [], [], []
        current = np.eye(4)
        current[2, 3] = .4
        def ik(target, seed):
            self.targets.append(target.copy())
            self.seeds.append(seed.copy())
            return solve(target)
        robot = Robot.__new__(Robot)
        robot.servo_open, robot.servo = True, 1
        robot.cfg = {'max_joint_step_deg': 2., 'min_z_m': .13, 'max_z_m': .6}
        robot.kinematics = SimpleNamespace(
            fkine=lambda *a, **k: current.copy(), ikine=ik,
            joint_limits={'lower': np.full(7, -np.pi), 'upper': np.full(7, np.pi)})
        robot.sdk = SimpleNamespace(SUCCESS=0, set_servoJ_pos=lambda fd, q: self.sent.append(q))
        target = current.copy()
        target[0, 3] = .004
        return robot, target

    def test_oversized_solution_reduces_cartesian_target_before_one_send(self):
        robot, target = self.make_robot(lambda t: np.r_[t[0, 3] * 1000, np.zeros(6)])
        q, accepted = robot.send(target, np.zeros(7))
        self.assertEqual(len(self.sent), 1)
        self.assertEqual(len(self.targets), 2)
        self.assertAlmostEqual(accepted[0, 3], .002)
        self.assertEqual(q[0], 2.)

    def test_branch_jump_is_rejected_without_any_send(self):
        robot, target = self.make_robot(lambda t: np.full(7, 80.))
        with self.assertRaisesRegex(RuntimeError, 'J1.*80.000deg.*retries exhausted'):
            robot.send(target, np.zeros(7))
        self.assertEqual(len(self.targets), 5)
        self.assertEqual(self.sent, [])

    def test_invalid_ik_never_sends(self):
        robot, target = self.make_robot(lambda t: np.full(7, np.nan))
        with self.assertRaisesRegex(RuntimeError, 'IK failed'):
            robot.send(target, np.zeros(7))
        self.assertEqual(self.sent, [])

    def test_valid_full_target_has_no_reduction(self):
        robot, target = self.make_robot(lambda t: np.zeros(7))
        _, accepted = robot.send(target, np.zeros(7))
        np.testing.assert_allclose(accepted, target)
        self.assertEqual(len(self.targets), 1)

    def test_adjacent_jump_rejected_even_when_within_measured_joint_limit(self):
        robot, target = self.make_robot(lambda t: np.r_[-1.9, np.zeros(6)])
        robot.last_sent_q = np.r_[1.9, np.zeros(6)]
        with self.assertRaisesRegex(RuntimeError, 'Adjacent command joint step'):
            robot.send(target, np.zeros(7))
        self.assertEqual(self.sent, [])
        np.testing.assert_array_equal(self.seeds[0], robot.last_sent_q)

    def test_successful_send_records_seed_but_failed_send_does_not_advance_it(self):
        robot, target = self.make_robot(lambda t: np.r_[.5, np.zeros(6)])
        robot.send(target, np.zeros(7))
        previous = robot.last_sent_q.copy()
        def reject(fd, q):
            return -1
        robot.sdk.set_servoJ_pos = reject
        with self.assertRaisesRegex(RuntimeError, 'RECEIVE_FAILED'):
            robot.send(target, np.zeros(7))
        np.testing.assert_array_equal(self.seeds[-1], previous)
        np.testing.assert_array_equal(robot.last_sent_q, previous)


if __name__ == '__main__':
    unittest.main()
