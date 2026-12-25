import base64
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import h5py
import numpy as np

from core import CAMERAS, EpisodeWriter
from media import FrameReader
from pack_media import pack
from export_teleop import export
from test_core import frame
from test_export import accept_for_test


class VideoStorageTests(unittest.TestCase):
    def test_pack_publication_failure_keeps_external_video_and_original_hdf5(self):
        with tempfile.TemporaryDirectory() as temp:
            writer = EpisodeWriter(temp, dict(task='snack', fps=30, image_storage='video'))
            image = np.full((16, 16, 3), 100, np.uint8)
            writer.append(frame(True, 2), {k: image for k in CAMERAS})
            path = writer.close()
            original = (path / 'data.hdf5').read_bytes()
            with patch('pack_media.Path.replace', side_effect=OSError('publish failed')):
                with self.assertRaises(OSError):
                    pack(path)
            self.assertEqual((path / 'data.hdf5').read_bytes(), original)
            self.assertEqual(len(list((path / 'videos').glob('*.mp4'))), 2)

    def test_video_writer_random_access_and_legacy_export(self):
        with tempfile.TemporaryDirectory() as temp:
            writer = EpisodeWriter(temp, dict(task='snack', fps=30, image_storage='video',
                schema='umi_dagger_v1', outcome='success'))
            for i in range(5):
                row = frame(True, 2)
                row['timestamp'] = 100 + i / 30
                image = np.full((32, 32, 3), [220 - i * 30, 0, 0], np.uint8)
                writer.append(row, {k: image for k in CAMERAS})
            path = writer.close()
            self.assertFalse((path / 'images').exists())
            self.assertEqual(len(list((path / 'videos').glob('*.mp4'))), 2)
            originals = {p.stem: p.read_bytes() for p in (path / 'videos').glob('*.mp4')}
            pack(path)
            self.assertFalse((path / 'videos').exists())
            with h5py.File(path / 'data.hdf5') as data:
                for key, payload in originals.items():
                    self.assertEqual(data['embedded_videos/' + key][:].tobytes(), payload)
            pack(path)  # Already packed: no changes or deletion of other files.
            rows = [json.loads(s) for s in (path / 'frames.jsonl').read_text().splitlines()]
            key = next(iter(CAMERAS))
            with FrameReader(path) as reader:
                for index in (4, 0, 1, 3):
                    bgr = reader.read(rows[index]['images'][key])
                    self.assertLess(abs(int(bgr[0, 0, 2]) - (220-index*30)), 10)
                for reference in ('../outside.jpg', 'videos/pika_depth_l.mp4#frame=-1',
                                  'videos/pika_depth_l.mp4#frame=999'):
                    with self.assertRaises(ValueError):
                        reader.read(reference)
            accept_for_test(path)
            export(path, path / 'teleop', min_frames=2)
            with h5py.File(path / 'teleop/episode0000/data.hdf5') as data:
                video = Path(temp) / 'decoded.mp4'
                video.write_bytes(base64.b64decode(data['cameraColor/pikaGripperDepthCamera'][()]))
                capture = cv2.VideoCapture(str(video))
                try:
                    self.assertEqual(int(capture.get(cv2.CAP_PROP_FRAME_COUNT)), 5)
                finally:
                    capture.release()

    def test_validation_failure_exits_writer_and_preserves_incomplete_status(self):
        with tempfile.TemporaryDirectory() as temp:
            writer = EpisodeWriter(temp, dict(task='snack', fps=30, image_storage='video'))
            with patch.object(writer.video, 'validate', side_effect=OSError('broken video')):
                with self.assertRaises(RuntimeError):
                    writer.close()
            self.assertFalse(writer.thread.is_alive())
            self.assertFalse(json.loads((writer.path / 'episode.json').read_text())['complete'])
