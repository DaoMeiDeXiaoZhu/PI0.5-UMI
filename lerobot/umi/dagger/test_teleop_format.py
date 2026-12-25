"""Compare the teleop contract against the actual original conversion code."""
import ast
import base64
import json
from pathlib import Path
import tempfile
import unittest

import cv2
import h5py
import numpy as np
from scipy.spatial.transform import Rotation

from export_teleop import CAMERAS, export
from teleop_format import teleop_arrays, training_frames
from test_export import accept_for_test


def rows():
    return [dict(index=i, timestamp=1000. + i / 30, generation=9, intervention=True,
        command_target_pose=[.3 + .001 * i, .1, .4, *Rotation.from_euler('xyz', [.2, .1, .03*i]).as_quat()],
        command_joint_degrees=[10+i, 20, 30, -35, 0, 0, 0],
        eef_pose=[.2, .1, .4, 0, 0, 0, 1, .8 - .1*i], hand_angle=.1,
        observation_state=[0, 0, 0, 0, 0, 0, 1, .5],
        action=[.009, 0, 0, 0, 0, 0, 1, .2], images={k:'image.jpg' for k in CAMERAS})
        for i in range(3)]


class TeleopFormatTests(unittest.TestCase):
    def test_pose_joint_units_and_hardware_gripper_match_original_writer(self):
        eef, joint = teleop_arrays(rows())
        self.assertEqual(eef.shape, (3, 14))
        self.assertEqual(joint.shape, (3, 8))
        self.assertEqual(eef.dtype, np.float32)
        np.testing.assert_allclose(eef[0, :3], [.3, .1, .4])
        np.testing.assert_allclose(eef[0, 3:6], [.2, .1, 0], atol=1e-6)
        np.testing.assert_allclose(eef[:, 7:], 0)
        np.testing.assert_allclose(joint[0, :7], np.radians([10, 20, 30, -35, 0, 0, 0]))
        np.testing.assert_allclose(joint[:, 7], eef[:, 6])
        self.assertAlmostEqual(float(eef[0, 6]), .8)

    def test_training_labels_match_actual_original_converter_functions(self):
        source = Path(__file__).resolve().parents[1] / 'pickup_0612/hdf5_to_parquet_v5.py'
        names = {'get_transform_matrix', 'get_absolute_pose_8d', 'get_action_8d'}
        functions = [node for node in ast.parse(source.read_text()).body
                     if isinstance(node, ast.FunctionDef) and node.name in names]
        namespace = {'np': np, 'R': Rotation}
        exec(compile(ast.Module(body=functions, type_ignores=[]), str(source), 'exec'), namespace)
        eef, _ = teleop_arrays(rows())
        anchor = np.linalg.inv(namespace['get_transform_matrix'](eef[0]))
        quat = None
        for i, (_, state, action) in enumerate(training_frames(rows())):
            expected_state, quat = namespace['get_absolute_pose_8d'](eef[i], anchor, quat)
            expected_action = namespace['get_action_8d'](eef[i], eef[i+1])
            np.testing.assert_allclose(state, expected_state, atol=1e-6)
            np.testing.assert_allclose(action, expected_action, atol=1e-6)
        self.assertEqual(len(list(training_frames(rows()))), 2)

    def test_intervention_does_not_silently_reset_original_task_anchor(self):
        _, state, _ = next(training_frames(rows(), [0, 0, 0, 0, 0, 0, 1]))
        np.testing.assert_allclose(state[:3], [.3, .1, .4], atol=1e-6)

    def test_legacy_hdf5_and_video_round_trip_without_changing_source(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            episode = root / 'raw_episode'
            episode.mkdir()
            (episode / 'episode.json').write_text(json.dumps(dict(
                schema='umi_dagger_v1', complete=True, outcome='success', task='Pick snack', fps=30)))
            cv2.imwrite(str(episode/'image.jpg'), np.full((16, 16, 3), [0, 0, 255], np.uint8))
            original = ''.join(json.dumps(r)+'\n' for r in rows())
            (episode/'frames.jsonl').write_text(original)
            accept_for_test(episode)
            output = root / 'standard'
            report = export(episode, output, min_frames=2)
            self.assertEqual(len(report['segments']), 1)
            with h5py.File(output/'episode0000/data.hdf5') as data:
                self.assertEqual(data['eef_pose'].shape, (3, 14))
                self.assertEqual(data['joint'].shape, (3, 8))
                for key, name in CAMERAS.items():
                    path = root / (name + '.mp4')
                    path.write_bytes(base64.b64decode(data['cameraColor/'+name][()]))
                    capture = cv2.VideoCapture(str(path))
                    count = 0
                    while True:
                        ok, frame = capture.read()
                        if not ok:
                            break
                        self.assertGreater(frame[0, 0, 2], 200)
                        count += 1
                    capture.release()
                    self.assertEqual(count, 3)
            self.assertEqual((episode/'frames.jsonl').read_text(), original)
            self.assertEqual(export(episode, output, min_frames=2), report)


if __name__ == '__main__':
    unittest.main()
