"""Pedal events may close only their current plot stage, never start motion."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from plot_review import PlotReview, write_stage


class Process:
    def __init__(self):
        self.returncode = None

    def poll(self):
        return self.returncode

    def terminate(self):
        self.returncode = -15

    def wait(self, timeout=None):
        return self.returncode


class PlotReviewTests(unittest.TestCase):
    def setUp(self):
        self.process = Process()
        with patch('plot_review.subprocess.Popen', return_value=self.process):
            self.review = PlotReview(Path('/fake/episode'), Path('/fake/viewer.py'))

    def tearDown(self):
        self.review.close()

    def test_first_two_enters_close_only_their_stage_third_is_new_episode(self):
        write_stage(self.review.folder, '2d')
        self.assertTrue(self.review.consume('toggle_model'))
        self.assertTrue((self.review.folder/'advance_2d').exists())
        self.assertFalse((self.review.folder/'advance_3d').exists())
        write_stage(self.review.folder, '3d')
        self.assertTrue(self.review.consume('toggle_model'))
        self.assertTrue((self.review.folder/'advance_3d').exists())
        write_stage(self.review.folder, 'done')
        self.assertFalse(self.review.consume('toggle_model'))

    def test_repeated_enter_before_acknowledgement_cannot_close_next_plot(self):
        write_stage(self.review.folder, '2d')
        for _ in range(3):
            self.assertTrue(self.review.consume('toggle_model'))
        self.assertFalse((self.review.folder/'advance_3d').exists())
        write_stage(self.review.folder, 'loading_3d')
        self.assertTrue(self.review.consume('toggle_model'))
        self.assertFalse((self.review.folder/'advance_3d').exists())

    def test_human_or_save_press_during_review_does_not_enable_motion(self):
        for stage in ('loading_2d', '2d', 'loading_3d', '3d'):
            write_stage(self.review.folder, stage)
            for key in ('human', 'save_success'):
                self.assertTrue(self.review.consume(key))

    def test_viewer_failure_requires_acknowledgement_before_a_new_start(self):
        self.process.returncode = 1
        self.assertTrue(self.review.consume('toggle_model'))
        self.assertFalse(self.review.consume('toggle_model'))


class SequentialFigureTests(unittest.TestCase):
    def test_only_one_figure_at_a_time_in_two_dimensional_then_3d_order(self):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        import numpy as np
        from visualize_episode import show_sequential
        arrays = dict(timestamp=np.array([1., 1.033]),
            eef_pose=np.array([[.3, 0, .4, 0, 0, 0, 1, .8], [.31, .01, .41, 0, 0, 0, 1, .8]]),
            command_target_pose=np.array([[.3, 0, .4, 0, 0, 0, 1], [.31, .01, .41, 0, 0, 0, 1]]),
            action=np.array([[0, 0, 0, 0, 0, 0, 1, .8]]*2),
            generation=np.ones(2), intervention=np.ones(2, bool))
        seen = []
        with tempfile.TemporaryDirectory() as temp:
            control = Path(temp)/'control'
            control.mkdir()
            def close_current(*args, **kwargs):
                numbers = plt.get_fignums()
                self.assertEqual(len(numbers), 1)
                figure = plt.figure(numbers[0])
                seen.append((len(figure.axes), [axis.name for axis in figure.axes]))
                plt.close(figure)
            with patch('visualize_episode.load_episode', return_value=arrays), \
                    patch('matplotlib.pyplot.show', side_effect=close_current):
                show_sequential(Path(temp), control)
            self.assertEqual(seen, [(2, ['rectilinear', 'rectilinear']), (1, ['3d'])])
            import json
            self.assertEqual(json.loads((control/'status.json').read_text())['stage'], 'done')
        plt.close('all')
