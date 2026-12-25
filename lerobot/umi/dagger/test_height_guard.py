"""Workspace behavior without ROS, model weights or robot connections."""
import unittest

import numpy as np

from core import ModelHeightGuard, pose_matrix


class HeightGuardTests(unittest.TestCase):
    def setUp(self):
        self.guard = ModelHeightGuard({'min_z_m': .13, 'max_z_m': .6,
            'model_height_guard': {'max_clip_m': .005, 'max_continuous_seconds': .5}})
        self.current = pose_matrix([.3, 0, .131, 0, 0, 0, 1])

    def test_small_overshoot_clips_but_does_not_mutate_input(self):
        target = self.current.copy()
        target[2, 3] = .128
        result, clipped = self.guard.apply(self.current, target, 10.)
        self.assertTrue(clipped)
        self.assertEqual(result[2, 3], .13)
        self.assertEqual(target[2, 3], .128)

    def test_sustained_violation_stops_and_reset_allows_fresh_handover(self):
        target = self.current.copy()
        target[2, 3] = .128
        self.guard.apply(self.current, target, 10.)
        self.guard.apply(self.current, target, 10.49)
        with self.assertRaisesRegex(RuntimeError, 'continuously requests'):
            self.guard.apply(self.current, target, 10.5)
        self.guard.reset()
        self.guard.apply(self.current, target, 20.)

    def test_return_to_valid_height_resets_timer(self):
        target = self.current.copy()
        target[2, 3] = .128
        self.guard.apply(self.current, target, 10.)
        self.guard.apply(self.current, self.current, 10.3)
        self.guard.apply(self.current, target, 11.)
        self.assertEqual(self.guard.since, 11.)

    def test_large_or_nonfinite_target_and_out_of_bounds_measurement_stop(self):
        for height in (.12, .61, np.nan):
            target = self.current.copy()
            target[2, 3] = height
            with self.assertRaises((ValueError, RuntimeError)):
                self.guard.apply(self.current, target, 10.)
        measured = self.current.copy()
        measured[2, 3] = .129
        with self.assertRaisesRegex(RuntimeError, 'Measured height'):
            self.guard.apply(measured, self.current, 10.)

    def test_upper_boundary_has_same_time_and_distance_limits(self):
        target = self.current.copy()
        target[2, 3] = .603
        result, clipped = self.guard.apply(self.current, target, 10.)
        self.assertTrue(clipped)
        self.assertEqual(result[2, 3], .6)
        with self.assertRaisesRegex(RuntimeError, 'continuously requests'):
            self.guard.apply(self.current, target, 10.5)


if __name__ == '__main__':
    unittest.main()
