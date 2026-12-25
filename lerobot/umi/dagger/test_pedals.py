import unittest
import json
from pathlib import Path

from pedals import Chords, Clicks, Tap, action_for, layout


SHARED = {'left': [28], 'middle': [29, 42, 47], 'right': [29, 42, 47]}
THREE = {'left': [28], 'middle': [29, 42, 47], 'right': [30]}


class PedalTests(unittest.TestCase):
    def test_configured_enter_h_b_map_to_requested_rollout_actions(self):
        pedal = json.loads(Path(__file__).with_name('config.json').read_text())['pedal']
        self.assertEqual(pedal['bindings'], {'left': [28], 'middle': [35], 'right': [48]})
        self.assertEqual(layout(pedal['bindings'], pedal['mode']), 'rollout')
        for code, expected in [(28, 'start_or_fail'), (35, 'toggle_human'), (48, 'save_success')]:
            self.assertEqual(action_for([code], 1, pedal['bindings'], pedal['mode']), expected)
        self.assertEqual(action_for([29, 42, 47], 1, pedal['bindings'], pedal['mode']), 'unknown')

    def test_single_mode_requires_unique_signals_and_maps_only_single_taps(self):
        self.assertEqual(layout(THREE, 'single'), 'single')
        for side, expected in [('left', 'toggle_model'), ('middle', 'human'), ('right', 'save_success')]:
            self.assertEqual(action_for(THREE[side], 1, THREE, 'single'), expected)
            self.assertEqual(action_for(THREE[side], 2, THREE, 'single'), 'unknown')
        with self.assertRaisesRegex(ValueError, '重复信号'):
            layout(SHARED, 'single')

    def test_rollout_mode_dispatches_one_released_tap_only_and_requires_unique_keys(self):
        bindings = {'left':[28], 'middle':[35], 'right':[48]}
        for side, action in [('left','start_or_fail'), ('middle','toggle_human'), ('right','save_success')]:
            self.assertEqual(action_for(bindings[side],1,bindings,'rollout'),action)
            self.assertEqual(action_for(bindings[side],2,bindings,'rollout'),'unknown')
        with self.assertRaises(ValueError):
            layout(SHARED,'rollout')

    def test_single_mode_release_debounce_finishes_without_double_click_wait(self):
        tracker = Chords()
        tracker.feed(30, 1, 1.)
        tracker.feed(30, 0, 1.1)
        tap = tracker.finish(1.19)
        self.assertIsNotNone(tap)
        self.assertEqual(action_for(tap.chord, 1, THREE, 'single'), 'save_success')
        self.assertIsNone(tracker.finish(2.))

    def test_two_signal_mode_maps_shared_middle_and_right_to_four_actions(self):
        self.assertEqual(layout(SHARED, 'two'), 'two')
        for side, single, double in [('left', 'model', 'pause'),
                                     ('middle', 'human', 'save_success'),
                                     ('right', 'human', 'save_success')]:
            self.assertEqual(action_for(SHARED[side], 1, SHARED, 'two'), single)
            self.assertEqual(action_for(SHARED[side], 2, SHARED, 'two'), double)
            self.assertEqual(action_for(SHARED[side], 3, SHARED, 'two'), 'unknown')
        self.assertEqual(action_for([30], 1, SHARED, 'two'), 'unknown')
        with self.assertRaises(ValueError):
            layout(THREE, 'two')
        with self.assertRaises(ValueError):
            layout({'left': [28], 'middle': [28], 'right': [28]}, 'two')

    def test_two_signal_double_save_does_not_first_enter_human_mode(self):
        clicks = Clicks()
        clicks.add(Tap(tuple(SHARED['middle']), 1., 1.05))
        self.assertIsNone(clicks.finish(1.3))
        clicks.add(Tap(tuple(SHARED['right']), 1.4, 1.45))
        self.assertIsNone(clicks.finish(1.7))
        chord, count = clicks.finish(2.)
        self.assertEqual(action_for(chord, count, SHARED, 'two'), 'save_success')
        self.assertIsNone(clicks.finish(3.))

    def test_identical_middle_and_right_refuse_six_actions(self):
        with self.assertRaises(ValueError):
            layout(SHARED)
        with self.assertRaises(ValueError):
            action_for([29, 42, 47], 1, SHARED)

    def test_all_six_actions_and_no_long_press_command(self):
        self.assertEqual(layout(THREE), 'three')
        for chord, single, double in [([28], 'model', 'pause'),
                                     ([29, 42, 47], 'human', 'quit'),
                                     ([30], 'save_success', 'save_failure')]:
            self.assertEqual(action_for(chord, 1, THREE), single)
            self.assertEqual(action_for(chord, 2, THREE), double)
            self.assertEqual(action_for(chord, 3, THREE), 'unknown')

    def test_held_pedal_repeats_count_as_one_tap(self):
        tracker = Chords()
        self.assertTrue(tracker.feed(28, 1, 1.))
        for t in (1.1, 1.2, 2.):
            self.assertFalse(tracker.feed(28, 2, t))
            self.assertIsNone(tracker.finish(t))
        tracker.feed(28, 0, 4.2)
        tap = tracker.finish(4.3)
        clicks = Clicks()
        clicks.add(tap)
        chord, count = clicks.finish(4.7)
        self.assertEqual(count, 1)
        self.assertEqual(action_for(chord, count, THREE), 'model')
        self.assertIsNone(clicks.finish(5))

    def test_combo_bounce_produces_one_physical_tap(self):
        tracker = Chords()
        downs = 0
        for start in (1., 1.06):
            for code in (29, 42, 47):
                downs += tracker.feed(code, 1, start)
            for code in (29, 42, 47):
                tracker.feed(code, 0, start+.01)
        self.assertEqual(downs, 1)
        tap = tracker.finish(1.2)
        self.assertEqual(tap.chord, (29, 42, 47))
        self.assertIsNone(tracker.finish(1.3))

    def test_right_double_click_never_first_commits_success(self):
        clicks = Clicks()
        clicks.add(Tap((30,), 1., 1.05))
        self.assertIsNone(clicks.finish(1.3))
        self.assertIsNone(clicks.finish(1.6, active=True))
        clicks.add(Tap((30,), 1.4, 1.65))
        self.assertIsNone(clicks.finish(1.8))
        chord, count = clicks.finish(2.2)
        self.assertEqual(action_for(chord, count, THREE), 'save_failure')
        self.assertIsNone(clicks.finish(3))

    def test_single_right_click_waits_then_commits_once(self):
        clicks = Clicks()
        clicks.add(Tap((30,), 1., 1.05))
        self.assertIsNone(clicks.finish(1.4))
        chord, count = clicks.finish(1.6)
        self.assertEqual(action_for(chord, count, THREE), 'save_success')

    def test_triples_and_mixed_pedals_are_rejected(self):
        for taps in [[Tap((28,),1,1.05), Tap((28,),1.2,1.25), Tap((28,),1.4,1.45)],
                     [Tap((28,),1,1.05), Tap((30,),1.2,1.25)]]:
            clicks = Clicks()
            for tap in taps:
                clicks.add(tap)
            chord, count = clicks.finish(2.)
            self.assertEqual(action_for(chord, count, THREE), 'unknown')


if __name__ == '__main__':
    unittest.main()
