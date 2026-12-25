"""Read-only timing/synchronization regressions; never initialize ROS or SDK."""
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from core import CAMERAS, pose_matrix, pose_vector
from hardware import Sensors
from observation import synchronized_values, policy_state


class RuntimeInputTests(unittest.TestCase):
    def snapshot_with_delay(self, camera_age, telemetry_age=.01):
        keys = [*CAMERAS, 'pose', 'hand', 'gripper']
        def value(age, key):
            payload = {'angle': .8, 'error': False} if key in ('hand', 'gripper') else key
            return (10.-age, 100.-age, payload)
        histories = {key: [value(camera_age, key)] for key in keys}
        values = {key: history[-1] for key, history in histories.items()}
        for key in ('pose', 'hand', 'gripper'):
            latest = value(telemetry_age, key)
            histories[key].append(latest)
            values[key] = latest
        sensor = SimpleNamespace(lock=threading.Lock(), values=values, histories=histories,
            sync_config={'enabled': True, 'max_age_seconds': .1, 'max_camera_age_seconds': .15,
                         'max_skew_seconds': .05, 'camera_skew_seconds': .025},
            get_clock=lambda: SimpleNamespace(now=lambda: SimpleNamespace(nanoseconds=100_000_000_000)))
        with patch('hardware.time.monotonic', return_value=10.):
            return Sensors.snapshot(sensor, .5)

    def test_short_camera_delay_uses_timestamp_matched_history(self):
        snapshot = self.snapshot_with_delay(.106)
        self.assertAlmostEqual(snapshot['observation_timestamp'], 99.894)
        self.assertAlmostEqual(snapshot['sensor_skew_seconds'], 0.)
        self.assertAlmostEqual(snapshot['sensor_timestamps']['gripper'], 99.894)

    def test_camera_beyond_150ms_still_stops(self):
        with self.assertRaisesRegex(RuntimeError, 'limit=0.150s'):
            self.snapshot_with_delay(.16)

    def test_live_control_feedback_still_stops_at_100ms(self):
        with self.assertRaisesRegex(RuntimeError, 'live control feedback.*limit=0.100s'):
            self.snapshot_with_delay(.13, telemetry_age=.12)

    def test_delayed_camera_still_gets_matching_high_rate_telemetry(self):
        sensor = SimpleNamespace(lock=threading.Lock(), receive_stats={}, values={}, histories={})
        def store(key, stamp):
            sec = int(stamp)
            msg = SimpleNamespace(header=SimpleNamespace(stamp=SimpleNamespace(
                sec=sec, nanosec=int(round((stamp-sec)*1e9)))))
            with patch('hardware.time.monotonic', return_value=stamp-90):
                Sensors.store(sensor, key, msg, stamp)
        for key in CAMERAS:
            store(key, 99.92)
        for key in ('pose', 'hand', 'gripper'):
            for i in range(20):
                store(key, 99.90+i*.005)
        selected, reference, skew = synchronized_values(sensor.histories, list(CAMERAS),
            10., 100., .1, .05, .025)
        self.assertAlmostEqual(reference, 99.92)
        for key in ('pose', 'hand', 'gripper'):
            self.assertAlmostEqual(selected[key][1], reference)
        self.assertLess(skew, 1e-6)

    def test_stale_camera_error_names_stream_and_source_age(self):
        histories = {k:[(9.99, 99.99, None)] for k in [*CAMERAS, 'pose', 'hand', 'gripper']}
        key = next(iter(CAMERAS))
        histories[key] = [(9.99, 99.7, None)]
        with self.assertRaises(RuntimeError) as error:
            synchronized_values(histories, list(CAMERAS), 10., 100., .1, .05, .025)
        self.assertIn(key, str(error.exception))
        self.assertIn('stamp_age=0.300s', str(error.exception))
        self.assertIn('limit=0.100s', str(error.exception))

    def test_rigid_policy_state_matches_original_inverse_for_nontrivial_rotations(self):
        anchor = pose_matrix([.4, -.1, .5, *Rotation.from_euler('xyz', [.2, .8, -.3]).as_quat()])
        pose = pose_matrix([.5, .05, .2, *Rotation.from_euler('xyz', [-.3, 1., .2]).as_quat()])
        expected = np.r_[pose_vector(np.linalg.inv(anchor) @ pose), .7]
        np.testing.assert_allclose(policy_state(anchor, pose, .7), expected, atol=1e-12)
