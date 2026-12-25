import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from export_corrections import CAMERA_KEYS, correction_segments, export, segment_timing
from review_corrections import create_review, load_review, save_review

def accept_for_test(episode):
    create_review(episode)
    document = load_review(episode)
    for segment in document["segments"]:
        segment["decision"] = "accept"
    save_review(episode, document)



class SegmentTests(unittest.TestCase):
    def test_never_mix_model_frames_handovers_or_long_gaps_in_one_chunk(self):
        def row(t, generation=1, human=True):
            return {'timestamp': t, 'generation': generation, 'intervention': human}
        rows = [row(0), row(.03), row(.06, human=False), row(.09),
                row(.12, generation=2), row(.15, generation=2), row(1, generation=2)]
        segments = list(correction_segments(rows, .1))
        self.assertEqual([len(segment) for segment in segments], [2, 1, 2, 1])
        self.assertTrue(all(r['intervention'] for s in segments for r in s))


class ExportPreflightTests(unittest.TestCase):
    def make_episode(self, root, name='episode0000', fps=30, interval=None):
        episode = root / name
        episode.mkdir()
        (episode / 'episode.json').write_text(json.dumps({
            'schema': 'umi_dagger_v1', 'complete': True, 'outcome': 'success',
            'task': 'Pick snack', 'fps': fps}))
        cv2.imwrite(str(episode / 'image.jpg'), np.zeros((16, 16, 3), np.uint8))
        rows = [{'index': i, 'timestamp': 1000 + i * (interval or 1 / fps),
                 'generation': 1, 'intervention': True,
                 'observation_state': [0, 0, 0, 0, 0, 0, 1, .5],
                 'action': [.001, 0, 0, 0, 0, 0, 1, .5],
                 'images': {key: 'image.jpg' for key in CAMERA_KEYS}} for i in range(5)]
        (episode / 'frames.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
        accept_for_test(episode)
        return episode

    def test_real_twenty_hz_cannot_be_exported_as_thirty_hz(self):
        with self.assertRaisesRegex(ValueError, '实际采样节奏'):
            segment_timing([{'timestamp': i * .05} for i in range(50)], 30)

    def test_legacy_hdf5_is_not_silently_treated_as_empty_dagger_data(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / 'data.hdf5').write_bytes(b'legacy placeholder')
            with self.assertRaisesRegex(ValueError, '旧普通采集格式'):
                export(root, root / 'output', 'local/test', plan=True)

    def test_plan_checks_mixed_fps_before_any_dataset_is_created(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            self.make_episode(root)
            self.make_episode(root, 'episode0001', fps=15)
            with self.assertRaisesRegex(ValueError, '混合帧率'):
                export(root, root / 'output', 'local/test', min_frames=2, plan=True)
            self.assertFalse((root / 'output').exists())

    def test_plan_decodes_images_and_rejects_corruption(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            episode = self.make_episode(root)
            (episode / 'image.jpg').write_bytes(b'broken jpeg')
            with self.assertRaisesRegex(ValueError, 'Cannot decode image'):
                export(root, root / 'output', 'local/test', min_frames=2, plan=True)

    def test_report_records_timing_and_does_not_overwrite(self):
        with tempfile.TemporaryDirectory() as temp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(temp)
            self.make_episode(root)
            report = root / 'report.json'
            export(root, root / 'output', 'local/test', min_frames=2, plan=True, report_path=report)
            data = json.loads(report.read_text())
            timing = data['selected_segments'][0]['timing']
            self.assertAlmostEqual(timing['measured_fps'], 30)
            self.assertFalse((root / 'output').exists())
            with self.assertRaises(FileExistsError):
                export(root, root / 'output', 'local/test', min_frames=2, plan=True, report_path=report)

    def test_plan_rejects_zero_state_quaternion(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            episode = self.make_episode(root)
            rows = [json.loads(line) for line in (episode / 'frames.jsonl').read_text().splitlines()]
            rows[0]['observation_state'][3:7] = [0, 0, 0, 0]
            (episode / 'frames.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
            with self.assertRaisesRegex(ValueError, 'Stale or invalid correction review'):
                export(root, root / 'output', 'local/test', min_frames=2, plan=True)


if __name__ == '__main__':
    unittest.main()
