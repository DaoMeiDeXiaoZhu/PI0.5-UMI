"""Run under the Python 3.12 lerobot environment; CPU and temporary data only."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

from training_round import CONTRACT


@unittest.skipIf(sys.version_info < (3, 12), 'LeRobot dataset integration requires its Python 3.12 environment')
class RoundIntegrationTests(unittest.TestCase):
    def test_pi05_forward_uses_padding_mask_in_both_reductions(self):
        import torch
        from types import SimpleNamespace
        from lerobot.policies.pi05.modeling_pi05 import PI05Policy
        from lerobot.utils.constants import OBS_LANGUAGE_TOKENS, OBS_LANGUAGE_ATTENTION_MASK
        losses = torch.tensor([[[2.] * 8, [100.] * 8]], requires_grad=True)
        model = SimpleNamespace(sample_noise=lambda shape, device: torch.zeros(shape, device=device),
                                sample_time=lambda size, device: torch.zeros(size, device=device),
                                forward=lambda *args: losses)
        policy = SimpleNamespace(_preprocess_images=lambda batch: ([], []),
                                 prepare_action=lambda batch: batch['action'], model=model,
                                 config=SimpleNamespace(output_features={'action': SimpleNamespace(shape=[8])}))
        batch = {'action': torch.zeros(1, 2, 8), 'action_is_pad': torch.tensor([[False, True]]),
                 OBS_LANGUAGE_TOKENS: torch.zeros(1, 1), OBS_LANGUAGE_ATTENTION_MASK: torch.ones(1, 1)}
        for reduction in ['mean', 'none']:
            loss, metrics = PI05Policy.forward(policy, batch, reduction=reduction)
            self.assertAlmostEqual(float(loss.mean()), 2.)
            self.assertEqual(metrics['loss_per_dim'], [2.] * 8)
        loss.mean().backward()
        self.assertEqual(float(losses.grad[0, 1].sum()), 0.)

    def test_real_split_aggregate_and_weighted_training_loader(self):
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
        from lerobot.datasets.group_sampler import make_group_sampler
        from training_round import build
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            features = {key: dict(dtype='float32', shape=(8,)) for key in ['observation.state', 'action']}
            sources = []
            for role in ('base', 'correction'):
                dataset = LeRobotDataset.create(f'local/{role}', fps=30, root=root / role,
                                                features=features, use_videos=False)
                for episode in range(20):
                    for frame in range(3):
                        value = np.array([episode, frame, 0, 0, 0, 0, 1, .5], dtype=np.float32)
                        dataset.add_frame({'observation.state': value, 'action': value, 'task': 'snack'})
                    dataset.save_episode()
                dataset.finalize()
                sources.append(dict(root=str(root / role), role=role, mass=.5, contract=CONTRACT))
            provenance = dict(complete=True, training_contract=CONTRACT,
                              review='explicit frame-range review, independent of task outcome',
                              episodes=[dict(source_episode=str(root / f'raw_{i}'),
                                             source_frame_indices=[0, 1, 2]) for i in range(20)])
            (root / 'correction/correction_provenance.json').write_text(json.dumps(provenance))
            checkpoint = root / 'checkpoint'
            checkpoint.mkdir()
            (checkpoint / 'config.json').write_text(json.dumps(dict(type='pi05',
                input_features={'observation.state': {'shape': [8]}},
                output_features={'action': {'shape': [8]}})))
            spec = dict(sources=sources, checkpoint=str(checkpoint), fps=30)
            command = build(spec, root / 'round')
            self.assertTrue((root / 'round/COMPLETE').exists())
            train = LeRobotDataset('local/dagger_train', root=root / 'round/train')
            validation = LeRobotDataset('local/dagger_validation', root=root / 'round/validation')
            self.assertEqual(train.num_frames + validation.num_frames, 120)
            sampler = make_group_sampler(train, root / 'round/sampling_groups.json')
            self.assertEqual(len(sampler), train.num_frames)
            self.assertEqual(train[next(iter(sampler))]['action'].shape, (8,))
            self.assertIn('--policy.push_to_hub=false', command)
            self.assertFalse(any('validation' in arg for arg in command))

    def test_two_frame_reviewed_export_has_one_real_action_and_padding_mask(self):
        import cv2
        from export_corrections import export, CAMERA_KEYS
        from test_export import accept_for_test
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
        from lerobot.processor.converters import batch_to_transition, transition_to_batch
        import torch
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            episode = root / 'raw'
            episode.mkdir()
            (episode / 'episode.json').write_text(json.dumps(dict(schema='umi_dagger_v1', complete=True,
                outcome='failure', fps=30, task='snack', robot_anchor_pose=[.3, 0, .4, 0, 0, 0, 1])))
            cv2.imwrite(str(episode / 'image.jpg'), np.zeros((224, 224, 3), dtype=np.uint8))
            rows = [dict(index=i, timestamp=100 + i / 30, generation=1, intervention=True,
                         command_target_pose=[.3 + .001 * i, 0, .4, 0, 0, 0, 1],
                         command_joint_degrees=[0] * 7, eef_pose=[.3, 0, .4, 0, 0, 0, 1, .8],
                         observation_state=[0, 0, 0, 0, 0, 0, 1, .8],
                         action=[.001, 0, 0, 0, 0, 0, 1, .8], images={k: 'image.jpg' for k in CAMERA_KEYS})
                    for i in range(2)]
            (episode / 'frames.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in rows))
            accept_for_test(episode)
            export(episode, root / 'dataset', 'local/short')
            dataset = LeRobotDataset('local/short', root=root / 'dataset', video_backend='pyav',
                                     delta_timestamps={'action': [i / 30 for i in range(50)]})
            self.assertEqual(len(dataset), 1)
            row = dataset[0]
            self.assertEqual(row['action'].shape, (50, 8))
            self.assertEqual(int((~row['action_is_pad']).sum()), 1)
            batch = {'action': row['action'].unsqueeze(0), 'action_is_pad': row['action_is_pad'].unsqueeze(0)}
            roundtrip = transition_to_batch(batch_to_transition(batch))
            torch.testing.assert_close(roundtrip['action_is_pad'], batch['action_is_pad'])


if __name__ == '__main__':
    unittest.main()
