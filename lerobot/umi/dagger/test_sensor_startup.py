"""Offline startup recovery and sensor-age diagnostics; no ROS graph or SDK."""
import contextlib
import io
import unittest
import threading
import time
from types import SimpleNamespace
from unittest.mock import patch

from hardware import Sensors, sensor_age_issues
from core import CAMERAS
from record import wait_sensors


class Clock:
    def __init__(self):
        self.value = 0.
    def now(self):
        return self.value
    def sleep(self, seconds):
        self.value += seconds


class SensorStartupTests(unittest.TestCase):
    def sensor_snapshot(self, angle, error, key='gripper'):
        now = time.monotonic()
        values = {k: (now, 100., None) for k in [*CAMERAS, 'pose']}
        for name in ('hand', 'gripper'):
            values[name] = (now, 100., {'angle': .8, 'error': False})
        values[key] = (now, 100., {'angle': angle, 'error': error})
        sensor = SimpleNamespace(values=values, lock=threading.Lock(),
            get_clock=lambda: SimpleNamespace(now=lambda: SimpleNamespace(nanoseconds=100_000_000_000)))
        return Sensors.snapshot(sensor, .5)

    def test_driver_endpoint_clipping_is_retained_without_pausing(self):
        for key in ('hand', 'gripper'):
            for angle in (0., 1.67):
                with self.subTest(key=key, angle=angle):
                    snapshot = self.sensor_snapshot(angle, True, key)
                    self.assertTrue(snapshot[key]['error'])
                    self.assertEqual(snapshot[key]['angle'], angle)

    def test_other_gripper_error_and_invalid_angles_still_stop(self):
        for key in ('hand', 'gripper'):
            for angle in (.8, 1e-8, 1.67 - 1e-8):
                with self.subTest(key=key, angle=angle):
                    with self.assertRaisesRegex(RuntimeError, 'reports an error: angle='):
                        self.sensor_snapshot(angle, True, key)
            for angle in (-.01, 1.68, float('nan')):
                with self.assertRaisesRegex(RuntimeError, 'Invalid'):
                    self.sensor_snapshot(angle, False, key)

    def wait(self, sensor, clock, **kwargs):
        with patch('record.time.monotonic', clock.now), patch('record.time.sleep', clock.sleep), \
                contextlib.redirect_stdout(io.StringIO()):
            return wait_sensors(sensor, {'freshness_seconds': .5}, **kwargs)

    def test_camera_recovers_after_model_load_without_changing_freshness_limit(self):
        clock = Clock()
        class Sensor:
            def snapshot(self, max_age):
                if max_age != .5:
                    raise AssertionError('Watchdog limit changed')
                if clock.value < .4:
                    raise RuntimeError('Missing/stale camera')
                return {'fresh': True}
            def check_owners(self):
                pass
        self.assertEqual(self.wait(Sensor(), clock, timeout=3., settle_seconds=.2), {'fresh': True})
        self.assertGreaterEqual(clock.value, .6)

    def test_permanently_stale_camera_times_out_instead_of_using_old_frames(self):
        clock = Clock()
        class Sensor:
            def snapshot(self, max_age):
                raise RuntimeError('camera stopped')
            def check_owners(self):
                raise AssertionError('Cannot pass a failed snapshot')
        with self.assertRaisesRegex(RuntimeError, 'camera stopped'):
            self.wait(Sensor(), clock, timeout=.3, settle_seconds=.1)

    def test_controller_conflict_never_passes_recovery(self):
        clock = Clock()
        class Sensor:
            def snapshot(self, max_age):
                return {}
            def check_owners(self):
                raise RuntimeError('another controller is active')
        with self.assertRaisesRegex(RuntimeError, 'another controller'):
            self.wait(Sensor(), clock, timeout=.3, settle_seconds=.1)

    def test_diagnostics_separate_receive_delay_from_source_timestamp_delay(self):
        key = 'observation.images.pika_depth_l'
        issues = sensor_age_issues({key: (9.95, 98., None)}, [key], .5, 10., 100.)
        self.assertIn('receive_age=0.050s', issues[0])
        self.assertIn('stamp_age=2.000s', issues[0])
        self.assertIn('/gripper/camera/color/image_raw', issues[0])
        self.assertEqual(sensor_age_issues({key: (9.95, 99.95, None)}, [key], .5, 10., 100.), [])


if __name__ == '__main__':
    unittest.main()
