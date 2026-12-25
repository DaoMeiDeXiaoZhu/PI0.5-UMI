import threading
import time
import unittest
from unittest.mock import patch

import numpy as np

from core import pose_matrix
from teleop_ik import BudgetedIK


class Solver:
    joint_limits = dict(lower=np.full(7, -np.pi), upper=np.full(7, np.pi))

    def fkine(self, q, unit='degrees'):
        return pose_matrix([q[0] / 100, 0, .4, 0, 0, 0, 1])

    def ikine(self, target, seed):
        self.fkine(seed)
        if target[0, 3] > .1:
            return None
        return np.r_[target[0, 3] * 100, np.zeros(6)]


class SlowSolver(Solver):
    def ikine(self, target, seed):
        for _ in range(10000):
            self.fkine(seed)
        return seed


class BudgetTests(unittest.TestCase):
    def runner(self, model=None):
        runner = BudgetedIK(model or Solver(), threading.Event(), {})
        runner.begin({})
        return runner

    def test_normal_target_keeps_original_numerical_solution(self):
        model = Solver()
        runner = self.runner(model)
        target = pose_matrix([.03, 0, .4, 0, 0, 0, 1])
        np.testing.assert_allclose(runner.ikine(target, np.zeros(7)), model.ikine(target, np.zeros(7)))
        self.assertEqual(runner.stats['fraction'], 1.)
        self.assertEqual(runner.stats['attempts'], 1)

    def test_failed_full_target_takes_shorter_step_without_random_seed(self):
        runner = self.runner()
        target = pose_matrix([.16, 0, .4, 0, 0, 0, 1])
        self.assertIsNone(runner.ikine(target, np.zeros(7)))
        q = runner.ikine(target, np.ones(7) * 5)  # Legacy random retry seed is ignored.
        self.assertAlmostEqual(q[0], 8.)
        self.assertEqual(runner.stats['fraction'], .5)
        self.assertAlmostEqual(target[0, 3], .16)

    def test_retry_count_is_bounded_and_failed_target_counted(self):
        runner = self.runner()
        target = pose_matrix([1., 0, .4, 0, 0, 0, 1])
        for _ in range(51):
            self.assertIsNone(runner.ikine(target, np.zeros(7)))
        self.assertEqual(runner.stats['attempts'], 2)
        packet = {}
        runner.begin(packet)
        self.assertEqual(packet['ik_diagnostics']['failed_targets'], 1)

    def test_expired_budget_and_cancel_never_return_motion(self):
        runner = self.runner()
        runner.deadline = time.monotonic() - 1
        self.assertIsNone(runner.ikine(np.eye(4), np.zeros(7)))
        runner.begin({})
        runner.stopped.set()
        self.assertIsNone(runner.ikine(np.eye(4), np.zeros(7)))

    def test_cooperative_deadline_interrupts_inside_solver(self):
        runner = self.runner(SlowSolver())
        # Deterministic monotonic clock: every operation advances 1ms.
        tick = iter(np.arange(0., 10., .001))
        with patch('teleop_ik.time.monotonic', side_effect=lambda: next(tick)):
            runner.begin({})
            self.assertIsNone(runner.ikine(np.eye(4), np.zeros(7)))
        self.assertEqual(runner.stats['timeouts'], 1)

    def test_branch_guard_rejects_large_joint_jump(self):
        class Jump(Solver):
            def ikine(self, target, seed):
                return np.ones(7) * 60
        runner = self.runner(Jump())
        self.assertIsNone(runner.ikine(np.eye(4), np.zeros(7)))
        self.assertFalse(runner.stats['solution_found'])
