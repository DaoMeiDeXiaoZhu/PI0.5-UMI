"""Offline checks of handover, geometry, command limits and correction storage."""
import json
import tempfile
import unittest
from pathlib import Path

import cv2
import h5py
import numpy as np
from scipy.spatial.transform import Rotation

from core import CAMERAS, EpisodeWriter, GripperSlew, Mode, limit_target, pose_matrix


class HandoverTests(unittest.TestCase):
    def test_rtc_cold_start_keeps_actions_and_replacement_skips_actual_commits(self):
        mode = Mode()
        mode.change('model')
        actions = [[i * .001, 0, 0, 0, 0, 0, 1, .5] for i in range(10)]
        raw = [[float(i)] * 8 for i in range(10)]
        mode.accept(mode.generation, actions, raw, 0)
        self.assertEqual(len(mode.actions), 10)
        mode.consume()
        mode.consume()
        mode.accept(mode.generation, actions, raw, 0)
        self.assertEqual(mode.committed, 2)
        self.assertEqual(len(mode.actions), 8)
        np.testing.assert_allclose(mode.raw_actions[0], raw[2])
        np.testing.assert_allclose(mode.actions[0], actions[2])

    def test_takeover_clears_both_spaces_and_invalidates_rtc_reply(self):
        mode = Mode()
        mode.change('model')
        generation = mode.generation
        action = [[0, 0, 0, 0, 0, 0, 1, .5]]
        mode.accept(generation, action, [[0.] * 8], 0)
        mode.consume()
        mode.change('human')
        self.assertEqual(mode.committed, 0)
        self.assertEqual(mode.raw_actions, [])
        self.assertFalse(mode.accept(generation, action, [[0.] * 8], 0))

    def test_rtc_invalid_raw_reply_cannot_partially_replace_the_queue(self):
        mode = Mode()
        mode.change('model')
        action = [[0, 0, 0, 0, 0, 0, 1, .5]]
        mode.accept(mode.generation, action, [[.25] * 8], 0)
        with self.assertRaises(ValueError):
            mode.accept(mode.generation, action, [[float('nan')] * 8], 0)
        np.testing.assert_allclose(mode.raw_actions[0], [.25] * 8)

    def test_late_model_reply_cannot_move_new_human_phase(self):
        mode = Mode()
        mode.change("model")
        old = mode.generation
        action = [[0., 0., 0., 0., 0., 0., 1., .5]]
        self.assertTrue(mode.accept(old, action))
        mode.change("human")
        self.assertFalse(mode.actions)
        self.assertFalse(mode.accept(old, action))
        mode.change("model")
        self.assertFalse(mode.accept(old, action))
        self.assertTrue(mode.accept(mode.generation, action))

    def test_chunk_validation_is_atomic(self):
        mode = Mode()
        mode.change("model")
        with self.assertRaises(ValueError):
            mode.accept(mode.generation, [[0, 0, 0, 0, 0, 0, 1, .5], [0] * 8])
        self.assertEqual(mode.actions, [])
        with self.assertRaises(ValueError):
            mode.accept(mode.generation, np.full((50, 8), np.nan))


class GeometryTests(unittest.TestCase):
    def test_human_handover_starts_at_robot_pose_at_arbitrary_heights(self):
        robot = pose_matrix([.3, -.1, .4, 0, 0, 0, 1])
        hand = pose_matrix([-.1, .7, .08, *Rotation.from_euler("xyz", [.4, -.2, .1]).as_quat()])
        target = robot @ np.linalg.inv(hand) @ hand
        np.testing.assert_allclose(target, robot, atol=1e-12)

    def test_motion_is_bounded_and_bad_heights_rejected(self):
        cfg = json.loads((Path(__file__).parent / "config.json").read_text())
        current = pose_matrix([.3, 0, .35, 0, 0, 0, 1])
        target = pose_matrix([.4, .1, .45, *Rotation.from_euler("z", .5).as_quat()])
        result = limit_target(current, target, cfg)
        self.assertLessEqual(np.linalg.norm(result[:3, 3] - current[:3, 3]), .005 + 1e-12)
        self.assertLessEqual(Rotation.from_matrix(result[:3, :3]).magnitude(), np.deg2rad(3) + 1e-12)
        target[2, 3] = 0
        with self.assertRaises(ValueError):
            limit_target(current, target, cfg)

    def test_gripper_has_no_overshoot_and_rejects_nan(self):
        slew = GripperSlew(1.5, 1.5, .01)
        for _ in range(10):
            previous = slew.value
            value = slew.step(.3, 1 / 30)
            self.assertLessEqual(abs(value - previous), .05 + 1e-12)
            self.assertGreaterEqual(value, .3)
        before = slew.value
        self.assertEqual(slew.step(before + .005, 1 / 30), before)
        with self.assertRaises(ValueError):
            slew.step(float("nan"), .1)


def frame(intervention, generation):
    return {"timestamp": 123., "observation_state": [0, 0, 0, 0, 0, 0, 1, .5],
            "eef_pose": [.3, 0, .35, 0, 0, 0, 1, .5], "joint_degrees": [0.] * 7,
            "command_joint_degrees": [.1] * 7, "action": [0, 0, .001, 0, 0, 0, 1, .4],
            "command_reference_pose": [.3, 0, .35, 0, 0, 0, 1],
            "command_target_pose": [.3, 0, .351, 0, 0, 0, 1],
            "intervention": intervention, "generation": generation, "hand_angle": .4,
            "hand_error": False, "control_dt": 1 / 30}


class StorageTests(unittest.TestCase):
    def test_round_trip_preserves_correction_labels_camera_colors_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as temp:
            writer = EpisodeWriter(temp, {"task": "整理桌面"})
            image = np.zeros((16, 16, 3), np.uint8)
            image[:, :, 0] = 255
            images = {k: image for k in CAMERAS}
            writer.append(frame(False, 1), images)
            writer.append(frame(True, 2), images)
            path = writer.close()
            with h5py.File(path / "data.hdf5") as data:
                self.assertEqual(data["action"].shape, (2, 8))
                self.assertEqual(data["intervention"][:].tolist(), [False, True])
            rows = [json.loads(s) for s in (path / "frames.jsonl").read_text().splitlines()]
            decoded = cv2.imread(str(path / rows[1]["images"][next(iter(CAMERAS))]))
            self.assertGreater(decoded[0, 0, 2], 240)
            self.assertLess(decoded[0, 0, 0], 10)
            self.assertEqual(json.loads((path / "episode.json").read_text())["correction_frames"], 1)
            second = EpisodeWriter(temp, {"task": "next"})
            self.assertNotEqual(second.path, path)
            second.close()

    def test_writer_failure_is_reported_and_raw_episode_is_not_marked_complete(self):
        with tempfile.TemporaryDirectory() as temp:
            writer = EpisodeWriter(temp, {"task": "test"})
            writer.error = OSError("disk full")
            with self.assertRaises(RuntimeError):
                writer.append(frame(True, 1), {})
            with self.assertRaises(RuntimeError):
                writer.close()
            meta = json.loads((writer.path / "episode.json").read_text())
            self.assertFalse(meta["complete"])


if __name__ == "__main__":
    unittest.main()
