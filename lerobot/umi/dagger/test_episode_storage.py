"""Completed rollout contract, recoverability, labeling and display-only plots."""
import base64
import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import h5py
import numpy as np

from core import CAMERAS, EpisodeWriter
from episode_io import journal_bytes, load_rows, load_metadata, episode_paths
from episode_storage import SCHEMA, finalize, rebuild_index, save_home_report
from export_teleop import export
from label_rollout import annotate
from media import FrameReader
from review_corrections import create_review, digest, load_review
from test_core import frame
from test_export import accept_for_test
from visualize_episode import load_episode, show_sequential


class CompactEpisodeTests(unittest.TestCase):
    def make_episode(self, folder, only_hdf5=False):
        writer = EpisodeWriter(folder, dict(schema='umi_dagger_v1', task='Pick snack', fps=30,
            image_storage='video', outcome='success', outcome_confirmed=False,
            collection_stage='dagger', checkpoint='/fake/checkpoint',
            hdf5_only=only_hdf5, write_dataset_index=not only_hdf5,
            robot_anchor_pose=[.3, 0, .35, 0, 0, 0, 1]))
        for i in range(6):
            row = frame(i >= 2, 2 if i >= 2 else 1)
            row['timestamp'] = 100 + i/30
            image = np.full((16, 16, 3), [220-i*20, 0, 0], dtype=np.uint8)
            writer.append(row, {k:image for k in CAMERAS})
        writer.event('pause', reason='pedal')
        return writer.close()

    def test_single_hdf5_contains_metadata_task_review_and_still_exports(self):
        with tempfile.TemporaryDirectory() as temp:
            episode=self.make_episode(Path(temp)/'raw',only_hdf5=True)
            create_review(episode)
            expected_digest=digest(episode)
            finalize(episode)
            self.assertEqual({p.name for p in episode.iterdir()},{'data.hdf5'})
            self.assertEqual(episode_paths(Path(temp)/'raw'),[episode])
            self.assertEqual(load_metadata(episode)['task'],'Pick snack')
            self.assertEqual(digest(episode),expected_digest)
            self.assertIsNotNone(load_review(episode))
            with h5py.File(episode/'data.hdf5') as data:
                self.assertEqual(data['instruction'].asstr()[()],'hdf5:/dagger/instructions_json')
                self.assertIn('dagger/instructions_json',data)
            accept_for_test(episode)
            report=export(episode,Path(temp)/'train',min_frames=2)
            self.assertEqual([x['frames'] for x in report['segments']],[4])
            annotate(episode,'success','Confirmed task success')
            save_home_report(episode,{'status':'complete'})
            self.assertEqual({p.name for p in episode.iterdir()},{'data.hdf5'})
            self.assertFalse((episode.parent/'manifest.csv').exists())
            self.assertTrue(load_metadata(episode)['outcome_confirmed'])
            self.assertEqual(load_metadata(episode)['return_home']['status'],'complete')
            with h5py.File(episode/'data.hdf5') as data:
                self.assertEqual(int(data['dagger/labels/success'][()]),1)

    def test_single_hdf5_creates_review_internally_after_finalizing(self):
        with tempfile.TemporaryDirectory() as temp:
            episode=self.make_episode(temp,only_hdf5=True)
            finalize(episode)
            self.assertEqual(create_review(episode),episode/'data.hdf5')
            self.assertEqual(len(load_review(episode)['segments']),1)
            self.assertFalse((episode/'correction_review.json').exists())

    def test_legacy_fields_archive_and_review_export_round_trip(self):
        with tempfile.TemporaryDirectory() as temp:
            episode = self.make_episode(temp)
            raw, events = journal_bytes(episode), journal_bytes(episode, 'events.jsonl')
            expected_digest = digest(episode)
            create_review(episode)
            rows = load_rows(episode)
            original_video = (episode/'videos/pika_depth_l.mp4').read_bytes()
            finalize(episode)
            self.assertEqual(journal_bytes(episode), raw)
            self.assertEqual(journal_bytes(episode, 'events.jsonl'), events)
            self.assertEqual(digest(episode), expected_digest)
            self.assertIsNotNone(load_review(episode))
            self.assertEqual(set(p.name for p in episode.iterdir()),
                {'data.hdf5', 'episode.json', 'instructions.json', 'correction_review.json'})
            with h5py.File(episode/'data.hdf5') as data:
                self.assertEqual(data.attrs['schema'], SCHEMA)
                self.assertEqual(data['eef_pose'].shape, (6, 14))
                self.assertEqual(data['eef_pose'].dtype, np.float32)
                self.assertEqual(data['joint'].shape, (6, 8))
                np.testing.assert_allclose(data['joint'][0,:7], np.radians(rows[0]['command_joint_degrees']))
                self.assertEqual(data['dagger/trace/eef_pose'].shape, (6, 8))
                self.assertEqual(base64.b64decode(data['cameraColor/pikaGripperDepthCamera'][()]), original_video)
                self.assertEqual(int(data['dagger/labels/success'][()]), -1)
                self.assertFalse(data['dagger/labels/valid'][()])
                baseline = Path('/home/user/pika_data/0-26-10-22/episode45/data.hdf5')
                if baseline.is_file():
                    with h5py.File(baseline) as original:
                        self.assertEqual(set(data.keys())-{'dagger'}, set(original.keys()))
                        self.assertEqual(data['eef_pose'].shape[1:], original['eef_pose'].shape[1:])
                        self.assertEqual(data['joint'].dtype, original['joint'].dtype)
            with FrameReader(episode) as reader:
                for row in (rows[-1], rows[0], rows[1]):
                    image = reader.read(row['images'][next(iter(CAMERAS))])
                    self.assertGreater(image[0,0,2], 100)
            arrays = load_episode(episode)
            np.testing.assert_allclose(arrays['eef_pose'], [r['eef_pose'] for r in rows])
            accept_for_test(episode)
            result = export(episode, Path(temp)/'training', min_frames=2)
            self.assertEqual([s['frames'] for s in result['segments']], [4])
            finalize(episode)  # idempotent

    def test_failed_publication_does_not_delete_raw_data(self):
        with tempfile.TemporaryDirectory() as temp:
            episode = self.make_episode(temp)
            original = (episode/'data.hdf5').read_bytes()
            with patch('episode_storage.Path.replace', side_effect=OSError('publication failed')):
                with self.assertRaises(OSError):
                    finalize(episode)
            self.assertEqual((episode/'data.hdf5').read_bytes(), original)
            self.assertTrue((episode/'frames.jsonl').is_file())
            self.assertTrue((episode/'videos/pika_depth_l.mp4').is_file())

    def test_home_and_confirmed_outcome_are_embedded_and_indexed(self):
        with tempfile.TemporaryDirectory() as temp:
            episode = self.make_episode(temp)
            finalize(episode)
            save_home_report(episode, {'status':'complete', 'max_error_deg':.4})
            self.assertFalse((episode/'return_home.json').exists())
            self.assertEqual(json.loads((episode/'episode.json').read_text())['return_home']['status'], 'complete')
            annotate(episode, 'failure', 'Dropped snack')
            with h5py.File(episode/'data.hdf5') as data:
                self.assertEqual(int(data['dagger/labels/success'][()]), 0)
                self.assertTrue(data['dagger/labels/valid'][()])
            with (Path(temp)/'manifest.csv').open(encoding='utf-8-sig') as stream:
                item = list(csv.DictReader(stream))[0]
            self.assertEqual(item['success_label'], '0')
            self.assertEqual(item['human_frames'], '4')
            annotate(episode, 'sensor_fault')
            with h5py.File(episode/'data.hdf5') as data:
                self.assertEqual(int(data['dagger/labels/success'][()]), -1)
                self.assertFalse(data['dagger/labels/valid'][()])

    def test_sequential_review_displays_without_creating_plots(self):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        with tempfile.TemporaryDirectory() as temp:
            episode = self.make_episode(temp)
            finalize(episode)
            with patch('matplotlib.pyplot.show', side_effect=lambda **kwargs: plt.close('all')):
                self.assertEqual(show_sequential(episode), [])
            self.assertFalse((episode/'plots').exists())
            self.assertEqual(list(episode.rglob('*.png')), [])
