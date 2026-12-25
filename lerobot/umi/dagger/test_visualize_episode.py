"""Discontinuities are omitted from plotted lines, never filled in as motion."""
import unittest

import numpy as np

from visualize_episode import broken_line, trajectory_breaks


class PlotContinuityTests(unittest.TestCase):
    def test_pause_gap_and_same_mode_resume_break_lines(self):
        arrays = dict(timestamp=np.array([1., 1.03, 6., 6.03]),
                      generation=np.array([4, 4, 9, 9]), intervention=np.zeros(4, bool))
        breaks = trajectory_breaks(arrays)
        np.testing.assert_array_equal(breaks, [True, False, True, False])
        points = broken_line(np.array([[0., 0, 0], [1., 0, 0], [2., 0, 0], [3., 0, 0]]), breaks)
        self.assertTrue(np.isnan(points[2]).all())
        np.testing.assert_array_equal(points[[0, 1, 3, 4], 0], [0, 1, 2, 3])

    def test_gap_inside_human_segment_is_not_a_straight_motion(self):
        arrays = dict(timestamp=np.array([1., 1.03, 4.67, 4.70]),
                      generation=np.full(4, 9), intervention=np.ones(4, bool))
        np.testing.assert_array_equal(trajectory_breaks(arrays), [True, False, True, False])

    def test_mode_change_breaks_line_even_without_large_time_gap(self):
        arrays = dict(timestamp=np.array([1., 1.03]),
                      generation=np.array([4, 9]), intervention=np.array([False, True]))
        np.testing.assert_array_equal(trajectory_breaks(arrays), [True, True])


if __name__ == '__main__':
    unittest.main()
