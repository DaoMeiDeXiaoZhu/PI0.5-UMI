"""Behavioral regressions for synchronization, reviewed labels and training rounds."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from core import CAMERAS, ModelHeightGuard, pose_matrix
from observation import policy_state, synchronized_values
from model_motion import ModelMotion
from test_model_motion import Kinematics
import test_export
from export_corrections import select_segments, segment_timing, timed_segments
from review_corrections import create_review, reviewed_rows
from training_round import make_plan, CONTRACT, file_hash
from evaluate_round import action_metrics

ROOT = Path(__file__).resolve().parents[2]


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class SynchronizationTests(unittest.TestCase):
    def histories(self):
        return {key: [(9.99, 99.99, key)] for key in [*CAMERAS, 'pose', 'hand', 'gripper']}

    def select(self, histories):
        return synchronized_values(histories, list(CAMERAS), 10., 100., .1, .05, .025)

    def test_uses_history_instead_of_mismatched_latest_cameras(self):
        history = self.histories()
        key = next(iter(CAMERAS))
        history[key].append((10., 100.04, 'bad_latest'))
        selected, stamp, skew = self.select(history)
        self.assertEqual(selected[key][2], key)
        self.assertAlmostEqual(stamp, 99.99)
        self.assertAlmostEqual(skew, 0)

    def test_rejects_fresh_but_unsynchronized_streams(self):
        history = self.histories()
        history['pose'] = [(9.98, 99.92, None)]
        with self.assertRaisesRegex(RuntimeError, 'synchronized sensor bundle'):
            self.select(history)

    def test_no_stale_or_future_camera_is_selected(self):
        for stamp in (99.8, 100.01):
            history = self.histories()
            history[next(iter(CAMERAS))] = [(9.99, stamp, None)]
            with self.assertRaises(RuntimeError):
                self.select(history)

    def test_state_uses_sent_fk_and_hardware_encoder(self):
        anchor = pose_matrix([.3, 0, .4, 0, 0, 0, 1])
        sent = anchor.copy()
        sent[0, 3] += .01
        state = policy_state(anchor, sent, .8)
        np.testing.assert_allclose(state, [.01, 0, 0, 0, 0, 0, 1, .8], atol=1e-7)


class ReviewedLabelsTests(unittest.TestCase):
    def episode(self, root):
        return test_export.ExportPreflightTests().make_episode(root)

    def test_two_frame_correction_survives_even_when_task_fails(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            episode = self.episode(root)
            meta = json.loads((episode / 'episode.json').read_text())
            meta['outcome'] = 'failure'
            (episode / 'episode.json').write_text(json.dumps(meta))
            review = json.loads((episode / 'correction_review.json').read_text())
            review['segments'][0]['end'] = 1
            (episode / 'correction_review.json').write_text(json.dumps(review))
            selected, _ = select_segments(root, 2, .1)
            self.assertEqual(len(selected), 1)
            self.assertEqual(len(selected[0][2]), 2)

    def test_pending_success_does_not_automatically_become_expert_data(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            episode = self.episode(root)
            (episode / 'correction_review.json').unlink()
            create_review(episode)
            selected, skipped = select_segments(root, 2, .1)
            self.assertFalse(selected)
            self.assertIn('no accepted', skipped[0]['reason'])

    def test_rejected_frames_are_never_bridged(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            episode = self.episode(root)
            path = episode / 'correction_review.json'
            review = json.loads(path.read_text())
            review['segments'] = [dict(start=0, end=1, generation=1, decision='accept'),
                                  dict(start=2, end=2, generation=1, decision='reject'),
                                  dict(start=3, end=4, generation=1, decision='accept')]
            path.write_text(json.dumps(review))
            selected, _ = select_segments(root, 2, .1)
            self.assertEqual([[r['index'] for r in part] for _, _, part in selected], [[0, 1], [3, 4]])

    def test_context_remains_unlabeled_and_cannot_be_reviewed_as_human(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            episode = self.episode(root)
            (episode / 'correction_review.json').unlink()
            rows = [json.loads(line) for line in (episode / 'frames.jsonl').read_text().splitlines()]
            rows[0]['intervention'] = False
            (episode / 'frames.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
            path = create_review(episode)
            review = json.loads(path.read_text())
            self.assertEqual(review['segments'][0]['pre_intervention_unlabeled_frames'], [0])
            review['segments'][0].update(start=0, decision='accept')
            path.write_text(json.dumps(review))
            with self.assertRaisesRegex(ValueError, 'model frame'):
                reviewed_rows(episode, rows)

    def test_timestamp_jitter_cannot_hide_behind_correct_mean(self):
        rows = [{'index': i, 'timestamp': t, 'generation': 1, 'intervention': True}
                for i, t in enumerate([0., .01, .066666667, .1])]
        with self.assertRaisesRegex(ValueError, '帧间隔抖动'):
            segment_timing(rows, 30)
        self.assertEqual([len(s) for s in timed_segments(rows, 30, .1, .2)], [1, 1, 2])


class ActionBudgetTests(unittest.TestCase):
    def test_five_sample_waypoint_fits_current_budget_with_ik_overhead(self):
        cfg = json.loads(Path(__file__).with_name('config.json').read_text())
        k = Kinematics()
        pose = k.fkine(np.zeros(7))
        motion = ModelMotion(k, pose, np.zeros(7), cfg)
        with patch('model_motion.time.monotonic', return_value=0.):
            result = motion.prepare([.0029, 0, 0, 0, 0, 0, 1, .2], pose, ModelHeightGuard(cfg), 0.)
        self.assertEqual(result['steps'], 5)
        np.testing.assert_allclose(result['goal'], [2.9, 0, 0, 0, 0, 0, 0])
        self.assertLessEqual(np.max(np.abs(motion.sample())), cfg['servo_profiles']['model']['vmax']*.01)

    def test_unachievable_action_period_does_not_send_or_consume_a_shortened_action(self):
        cfg = json.loads(Path(__file__).with_name('config.json').read_text())
        cfg['model_execution']['timing_policy'] = 'strict'
        k = Kinematics()
        pose = k.fkine(np.zeros(7))
        motion = ModelMotion(k, pose, np.zeros(7), cfg)
        with self.assertRaisesRegex(RuntimeError, 'time scale'):
            motion.prepare([.008, 0, 0, 0, 0, 0, 1, .2], pose, ModelHeightGuard(cfg), 0.)
        self.assertIsNone(motion.pending)
        np.testing.assert_array_equal(motion.pose, pose)

    def test_recorded_4point88_degree_goal_finishes_at_same_velocity_without_80ms_rejection(self):
        cfg = json.loads(Path(__file__).with_name('config.json').read_text())
        k = Kinematics()
        pose = k.fkine(np.zeros(7))
        motion = ModelMotion(k, pose, np.zeros(7), cfg)
        with patch('model_motion.time.monotonic', return_value=0.):
            pending = motion.prepare([.00488, 0, 0, 0, 0, 0, 1, .2], pose, ModelHeightGuard(cfg), 0.)
        self.assertEqual(pending['steps'], 9)
        self.assertAlmostEqual(pending['planned_seconds'], .09)
        self.assertAlmostEqual(pending['expected_seconds'], .14)
        self.assertAlmostEqual(pending['execution_budget_seconds'], .75)
        previous = np.zeros(7)
        for i in range(9):
            q = motion.sample()
            self.assertLessEqual(abs(q-previous).max(), .6)
            previous = q
            motion.acknowledge(i*.01)
        self.assertAlmostEqual(motion.joints[0], 4.88)
        self.assertIsNone(motion.pending)

    def test_expensive_first_ik_return_is_rejected_before_dispatch(self):
        cfg = json.loads(Path(__file__).with_name('config.json').read_text())
        k = Kinematics()
        pose = k.fkine(np.zeros(7))
        motion = ModelMotion(k, pose, np.zeros(7), cfg)
        with patch('model_motion.time.monotonic', side_effect=[0., 0., .1]):
            with self.assertRaisesRegex(RuntimeError, 'time budget'):
                motion.prepare([.001, 0, 0, 0, 0, 0, 1, .2], pose, ModelHeightGuard(cfg), 0.)
        self.assertIsNone(motion.pending)

    def test_velocity_limited_policy_still_rejects_overlong_waypoint(self):
        cfg = json.loads(Path(__file__).with_name('config.json').read_text())
        cfg['model_execution']['max_velocity_limited_waypoint_seconds'] = .05
        k = Kinematics()
        pose = k.fkine(np.zeros(7))
        motion = ModelMotion(k, pose, np.zeros(7), cfg)
        with self.assertRaisesRegex(RuntimeError, 'time scale'):
            motion.prepare([.00488, 0, 0, 0, 0, 0, 1, .2], pose, ModelHeightGuard(cfg), 0.)
        self.assertIsNone(motion.pending)


class TrainingLossTests(unittest.TestCase):
    def test_short_segment_padding_has_zero_gradient(self):
        reduce = load_module('pi05_losses', 'src/lerobot/policies/pi05/losses.py').reduce_action_losses
        loss = torch.tensor([[[1., 3.], [100., 100.]], [[2., 4.], [6., 8.]]], requires_grad=True)
        per_sample, _ = reduce(loss, torch.tensor([[False, True], [False, False]]))
        torch.testing.assert_close(per_sample, torch.tensor([2., 5.]))
        per_sample.mean().backward()
        torch.testing.assert_close(loss.grad[0, 1], torch.zeros(2))

    def test_missing_padding_flags_preserve_legacy_loss(self):
        reduce = load_module('pi05_losses', 'src/lerobot/policies/pi05/losses.py').reduce_action_losses
        loss = torch.randn(2, 50, 8)
        per_sample, per_dim = reduce(loss)
        torch.testing.assert_close(per_sample.mean(), loss.mean())
        torch.testing.assert_close(per_dim, loss.mean(dim=(0, 1)))

    def test_group_masses_hold_independent_of_frame_counts(self):
        make_sampler = load_module('group_sampler', 'src/lerobot/datasets/group_sampler.py').make_group_sampler
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / 'meta').mkdir()
            (root / 'meta/info.json').write_text('{}')
            document = {'num_frames': 10, 'info_sha256': file_hash(root / 'meta/info.json'),
                        'groups': [dict(start=0, end=8, mass=.5), dict(start=8, end=10, mass=.5)]}
            path = root / 'groups.json'
            path.write_text(json.dumps(document))
            class Dataset:
                episodes = None
                def __len__(self): return 10
            data = Dataset()
            data.root = root
            sampler = make_sampler(data, path, [0, 1, 2, 8])
            self.assertAlmostEqual(float(sampler.weights[:8].sum()), .5)
            self.assertAlmostEqual(float(sampler.weights[8:].sum()), .5)
            self.assertEqual(float(sampler.weights[9]), 0.)
            document['info_sha256'] = 'wrong'
            path.write_text(json.dumps(document))
            with self.assertRaisesRegex(ValueError, 'different dataset'):
                make_sampler(data, path)

    def test_quaternion_sign_does_not_change_evaluation_error(self):
        labels = np.array([[.01, 0, 0, 0, 0, 0, 1, .8]])
        predictions = labels.copy()
        predictions[:, 3:7] *= -1
        result = action_metrics(predictions, labels)
        self.assertEqual(result['rotation_mean_deg'], 0.)


class RoundPlanTests(unittest.TestCase):
    def fixture(self, root):
        checkpoint = root / 'checkpoint'
        checkpoint.mkdir()
        shape = {'observation.state': {'shape': [8]}}
        (checkpoint / 'config.json').write_text(json.dumps(dict(type='pi05', input_features=shape,
                                                               output_features={'action': {'shape': [8]}})))
        info = dict(codebase_version='v3.0', fps=30, robot_type='test', total_episodes=30,
                    features={k: dict(shape=[8], dtype='float32') for k in ['observation.state', 'action']})
        sources = []
        for role in ('base', 'correction'):
            path = root / role
            (path / 'meta').mkdir(parents=True)
            (path / 'meta/info.json').write_text(json.dumps(info))
            if role == 'correction':
                provenance = dict(complete=True, training_contract=CONTRACT,
                    review='explicit frame-range review, independent of task outcome',
                    episodes=[dict(source_episode=str(root / f'raw_{i}'), source_frame_indices=[0, 1]) for i in range(30)])
                (path / 'correction_provenance.json').write_text(json.dumps(provenance))
            sources.append(dict(root=str(path), role=role, contract=CONTRACT, mass=.5))
        return dict(checkpoint=str(checkpoint), sources=sources, fps=30)

    def test_split_is_stable_and_no_raw_episode_leaks_between_splits(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            spec = self.fixture(root)
            path = root / 'correction/correction_provenance.json'
            provenance = json.loads(path.read_text())
            # Two independent correction segments from the same original task.
            provenance['episodes'][1]['source_episode'] = provenance['episodes'][0]['source_episode']
            provenance['episodes'][1]['source_frame_indices'] = [3, 4]
            path.write_text(json.dumps(provenance))
            first = make_plan(spec)
            self.assertEqual(first, make_plan(spec))
            splits = first['sources'][1]['splits']
            self.assertEqual(0 in splits['train'], 1 in splits['train'])
            self.assertFalse(set(splits['train']) & set(splits['validation']))

    def test_repeated_correction_frames_and_false_fps_are_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            spec = self.fixture(root)
            source = spec['sources'][1]
            duplicate = root / 'duplicate'
            import shutil
            shutil.copytree(source['root'], duplicate)
            spec['sources'].append({**source, 'root': str(duplicate)})
            with self.assertRaisesRegex(ValueError, 'Overlapping correction'):
                make_plan(spec)
            spec['sources'].pop()
            info_path = root / 'correction/meta/info.json'
            info = json.loads(info_path.read_text())
            info['fps'] = 15
            info_path.write_text(json.dumps(info))
            with self.assertRaisesRegex(ValueError, 'time scales'):
                make_plan(spec)


if __name__ == '__main__':
    unittest.main()
