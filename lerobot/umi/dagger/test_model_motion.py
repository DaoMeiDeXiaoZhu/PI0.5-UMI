"""Full-waypoint model execution with fake kinematics/SDK, no hardware."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np

from core import ModelHeightGuard, pose_matrix
from hardware import Robot
from model_motion import ModelMotion
from record import Session
from test_session import FakeModel, FakeRobot, FakeSensors


class Kinematics:
    joint_limits = {'lower': np.full(7, -np.pi), 'upper': np.full(7, np.pi)}

    def fkine(self, q, unit='degrees'):
        return pose_matrix([.3 + q[0] * .001, 0, .35, 0, 0, 0, 1])

    def ikine(self, target, seed):
        return np.r_[(target[0, 3] - .3) * 1000., np.zeros(6)]


def config():
    cfg = json.loads(Path(__file__).with_name('config.json').read_text())
    # Legacy executor regressions explicitly allow stretched waypoints.
    # New production time-budget behavior is covered in test_dagger_fixes.
    cfg['model_execution'].pop('max_waypoint_seconds', None)
    cfg['visualization']['enabled'] = False
    cfg['return_home']['enabled'] = False
    cfg['teleop_export']['enabled'] = False
    cfg['storage_format'] = 'native'
    cfg['hdf5_only'] = False
    return cfg


class ModelMotionTests(unittest.TestCase):
    def setUp(self):
        self.cfg = config()
        self.k = Kinematics()
        self.pose = self.k.fkine(np.zeros(7))
        self.motion = ModelMotion(self.k, self.pose, np.zeros(7), self.cfg)
        self.guard = ModelHeightGuard(self.cfg)

    def test_full_waypoint_is_preserved_and_samples_obey_velocity_bound(self):
        action = [.008, 0, 0, 0, 0, 0, 1, .2]
        packet = self.motion.prepare(action, self.pose, self.guard, 1.)
        self.assertAlmostEqual(packet['target'][0, 3], .308)
        previous = np.zeros(7)
        for index in range(packet['steps']):
            q = self.motion.sample()
            bound = self.cfg['servo_profiles']['model']['vmax'] * self.motion.period
            self.assertLessEqual(np.max(np.abs(q - previous)), bound + 1e-9)
            complete = self.motion.acknowledge(1. + index * .01)
            self.assertEqual(complete, index == packet['steps'] - 1)
            previous = q
        self.assertAlmostEqual(self.motion.pose[0, 3], .308)
        self.motion.prepare(action, self.pose, self.guard, 2.)
        self.assertAlmostEqual(self.motion.pending['target'][0, 3], .316)

    def test_failed_ik_does_not_fall_back_to_shortened_target(self):
        targets = []
        def fail(target, seed):
            targets.append(target.copy())
            return None
        self.k.ikine = fail
        with self.assertRaisesRegex(RuntimeError, 'full-target IK failed'):
            self.motion.prepare([.008, 0, 0, 0, 0, 0, 1, .2], self.pose, self.guard, 1.)
        self.assertEqual(len(targets), 51)
        self.assertTrue(all(abs(t[0, 3] - .308) < 1e-9 for t in targets))
        self.assertIsNone(self.motion.pending)

    def test_small_measured_height_error_is_tolerated_without_lowering_target(self):
        current = self.pose.copy()
        current[2, 3] = .1199
        target = current.copy()
        target[2, 3] = .12
        accepted, _ = self.guard.apply(current, target, 1.)
        self.assertEqual(accepted[2, 3], .12)
        current[2, 3] = .118
        with self.assertRaisesRegex(RuntimeError, 'Measured height'):
            self.guard.apply(current, target, 1.)

    def test_original_height_clipping_never_sends_below_floor_or_accumulates_overshoot(self):
        current = self.pose.copy()
        current[2, 3] = .12
        target = current.copy()
        target[2, 3] = .10
        for now in (1., 2., 3.):
            accepted, clipped = self.guard.apply(current, target, now)
            self.assertTrue(clipped)
            self.assertEqual(accepted[2, 3], .12)

    def test_sdk_guard_rejects_jump_and_does_not_advance_on_send_failure(self):
        robot = Robot.__new__(Robot)
        robot.servo_open, robot.servo = True, 1
        robot.cfg, robot.kinematics = self.cfg, self.k
        robot.last_sent_q = np.zeros(7)
        sent = []
        robot.sdk = SimpleNamespace(SUCCESS=0, set_servoJ_pos=lambda fd, q: sent.append(q))
        with self.assertRaisesRegex(RuntimeError, 'velocity bound'):
            robot.send_model_sample(np.ones(7), np.zeros(7))
        self.assertEqual(sent, [])
        def fail(fd, q):
            return -1
        robot.sdk.set_servoJ_pos = fail
        with self.assertRaisesRegex(RuntimeError, 'RECEIVE_FAILED'):
            robot.send_model_sample(np.full(7, .2), np.zeros(7))
        np.testing.assert_array_equal(robot.last_sent_q, np.zeros(7))

    def test_floor_clamp_continues_horizontal_motion_and_can_lift(self):
        class FloorKinematics(Kinematics):
            def fkine(self, q, unit='degrees'):
                return pose_matrix([.3 + q[0]*.001, 0, .121 + q[1]*.001,
                                    0, 0, 0, 1])
            def ikine(self, target, seed):
                # Mimic the actual solver's sub-millimetre height residual.
                return np.r_[(target[0,3]-.3)*1000,
                             (target[2,3]-.121-.0003)*1000, np.zeros(5)]
        k = FloorKinematics()
        cfg = config()
        cfg['model_height_guard']['ik_margin_m'] = .001
        motion = ModelMotion(k, k.fkine(np.zeros(7)), np.zeros(7), cfg)
        guard = ModelHeightGuard(cfg)
        measured = motion.pose.copy()
        for i in range(25):
            packet = motion.prepare([.001,0,-.005,0,0,0,1,.2], measured, guard, float(i))
            self.assertFalse(packet['height_hold'])
            self.assertAlmostEqual(packet['target'][2,3], .12)
            while motion.pending is not None:
                measured = k.fkine(motion.sample())
                self.assertGreaterEqual(measured[2,3], .12)
                motion.acknowledge(float(i))
        self.assertAlmostEqual(motion.pose[0,3], .325)
        packet = motion.prepare([0,0,.01,0,0,0,1,.2], measured, guard, 26.)
        self.assertGreater(packet['target'][2,3], .12)
        self.assertFalse(packet['height_hold'])

    def test_unsafe_height_interpolation_holds_then_accepts_next_action(self):
        original_fk = self.k.fkine
        def dipping_fk(q, unit='degrees'):
            result = original_fk(q, unit)
            if .1 < q[0] < .9:
                result[2,3] = .119
            return result
        self.k.fkine = dipping_fk
        packet = self.motion.prepare([.001,0,0,0,0,0,1,.2], self.pose, self.guard, 1.)
        self.assertTrue(packet['height_hold'])
        while self.motion.pending is not None:
            np.testing.assert_array_equal(self.motion.sample(), np.zeros(7))
            self.motion.acknowledge(1.)
        np.testing.assert_array_equal(self.motion.pose, self.pose)
        # A subsequent feasible direction is executed, with no downward debt.
        packet = self.motion.prepare([-.001,0,0,0,0,0,1,.2], self.pose, self.guard, 2.)
        self.assertFalse(packet['height_hold'])
        self.assertAlmostEqual(packet['target'][0,3], .299)

    def test_sdk_checks_interpolated_fk_height_before_any_motion(self):
        robot = Robot.__new__(Robot)
        robot.servo_open, robot.servo = True, 1
        robot.cfg = self.cfg
        robot.last_sent_q = np.zeros(7)
        robot.kinematics = SimpleNamespace(joint_limits=self.k.joint_limits,
            fkine=lambda q, unit: pose_matrix([.3, 0, .119 if q[0] else .4, 0, 0, 0, 1]))
        sent = []
        robot.sdk = SimpleNamespace(SUCCESS=0, set_servoJ_pos=lambda *args: sent.append(args))
        with self.assertRaisesRegex(RuntimeError, 'FK height'):
            robot.send_model_sample(np.full(7, .2), np.zeros(7))
        self.assertEqual(sent, [])
        np.testing.assert_array_equal(robot.last_sent_q, np.zeros(7))


class InterpolatedSessionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.output = contextlib.redirect_stdout(io.StringIO())
        self.output.__enter__()
        self.clock = 100.
        self.time_patch = patch('record.time.monotonic', side_effect=lambda: self.clock)
        self.time_patch.start()
        self.sensor, self.robot, self.model = FakeSensors(), FakeRobot(), FakeModel()
        self.robot.kinematics = Kinematics()
        self.samples = []
        def send(q, measured):
            self.assertTrue(self.robot.enabled)
            self.samples.append(q.copy())
            self.robot.transform = self.robot.kinematics.fkine(q)
        self.robot.send_model_sample = send
        cfg = config()
        cfg['model_execution']['interpolation_steps'] = 5
        self.session = Session(cfg, self.sensor, self.robot, self.model, Path(self.temp.name), 'test')
        self.session.start_episode()
        self.session.change('model')
        self.session.tick()
        self.request = self.model.requests.get_nowait()
        self.reply = dict(ok=True, rtc=True, generation=self.request[3], action_index_before=0,
            round_trip_seconds=.1, actions=[[.001, 0, 0, 0, 0, 0, 1, .2]] * 50,
            raw_actions=[[.25] * 8] * 50)
        self.session.accept_model_reply(self.reply)

    def tearDown(self):
        self.session.finish('test')
        self.time_patch.stop()
        self.output.__exit__(None, None, None)
        self.temp.cleanup()

    def tick(self):
        self.clock += .011
        self.session.tick()

    def test_inference_state_uses_sent_fk_and_encoder_despite_tracking_lag(self):
        self.robot.last_sent_q = np.r_[5., np.zeros(6)]
        self.robot.transform = self.robot.kinematics.fkine(np.zeros(7))
        self.session.model_gripper = .2
        self.session.mode.actions.clear()
        self.session.mode.raw_actions.clear()
        self.session.waiting = None
        self.tick()
        request = self.model.requests.get_nowait()
        self.assertAlmostEqual(float(request[1][0]), .005)
        self.assertAlmostEqual(float(request[1][7]), .9)

    def test_consume_and_gripper_wait_for_complete_waypoint(self):
        for _ in range(4):
            self.tick()
            self.assertEqual(self.session.mode.committed, 0)
            self.assertEqual(self.sensor.commands, [])
        self.tick()
        self.assertEqual(len(self.samples), 5)
        self.assertEqual(self.session.mode.committed, 1)
        self.assertEqual(self.sensor.commands, [.2])
        self.assertAlmostEqual(self.session.command_pose[0, 3], .301)

    def test_three_sample_setting_advances_action_without_dropping_waypoint(self):
        self.session.model_motion.min_steps = 3
        for _ in range(3):
            self.tick()
        self.assertEqual(len(self.samples), 3)
        self.assertEqual(self.session.mode.committed, 1)
        self.assertAlmostEqual(self.session.command_pose[0, 3], .301)

    def test_scheduler_stall_watchdog_does_not_send_or_consume_next_sample(self):
        self.tick()
        budget = self.session.model_motion.pending['execution_budget_seconds']
        sent = len(self.samples)
        self.clock += budget + .02
        with self.assertRaisesRegex(RuntimeError, '卡顿超时'):
            self.session.tick()
        self.assertEqual(len(self.samples), sent)
        self.assertEqual(self.session.mode.committed, 0)

    def test_healthy_progress_is_not_rejected_only_for_exceeding_81ms_total(self):
        self.session.model_motion.min_steps = 3
        self.tick()
        # Logged failure: 3 samples with short individual delays could exceed
        # the old 81ms total timer without a single long scheduling stall.
        for _ in range(2):
            self.clock += .045
            self.session.tick()
        self.assertEqual(self.session.mode.committed, 1)
        self.assertEqual(len(self.samples), 3)

    def test_long_single_sample_gap_still_stops_before_sdk_send(self):
        self.tick()
        sent = len(self.samples)
        self.clock += .11
        with self.assertRaisesRegex(RuntimeError, '伺服发送中断'):
            self.session.tick()
        self.assertEqual(len(self.samples), sent)
        self.assertEqual(self.session.mode.committed, 0)

    def test_scheduler_does_not_wait_second_full_period_after_early_due_check(self):
        self.tick()
        motion = self.session.model_motion
        motion.last_sample = self.clock
        self.session.model_query_seconds = .002
        self.clock += .003
        self.assertAlmostEqual(self.session.loop_delay(self.clock), .005)
        self.clock += .006
        self.assertFalse(motion.due(self.clock))
        self.assertEqual(self.session.loop_delay(self.clock), 0.)
        self.clock += .002
        self.assertTrue(motion.due(self.clock))

    def test_pause_cancels_remaining_samples_and_invalidates_model_reply(self):
        self.tick()
        self.session.pause('pedal')
        self.tick()
        self.assertEqual(len(self.samples), 1)
        self.assertIsNone(self.session.model_motion)
        self.assertEqual(self.session.mode.committed, 0)
        self.assertFalse(self.session.accept_model_reply(self.reply))

    def test_pedal_arriving_during_ik_prevents_first_sample(self):
        ikine = self.robot.kinematics.ikine
        def pending_pedal(target, seed):
            self.session.keys.put('@pedal:down')
            return ikine(target, seed)
        self.robot.kinematics.ikine = pending_pedal
        self.tick()
        self.assertEqual(self.samples, [])

    def test_sdk_error_does_not_advance_interpolation_or_rtc_progress(self):
        def fail(q, measured):
            raise RuntimeError('SDK failure')
        self.robot.send_model_sample = fail
        with self.assertRaisesRegex(RuntimeError, 'SDK failure'):
            self.tick()
        self.assertEqual(self.session.model_motion.pending['index'], 0)
        self.assertEqual(self.session.mode.committed, 0)

    def test_stale_sensor_stops_before_next_interpolation_sample(self):
        self.tick()
        self.sensor.stale = True
        with self.assertRaisesRegex(RuntimeError, 'stale input'):
            self.tick()
        self.assertEqual(len(self.samples), 1)

    def test_rtc_merge_waits_for_active_action_and_skips_completed_prefix(self):
        # Prefetch is triggered at 45 remaining, while action 6 is executing.
        for _ in range(26):
            self.tick()
        request = self.model.requests.get_nowait()
        self.assertEqual(request[4]['action_index_before'], 5)
        reply = {**self.reply, 'action_index_before': 5,
                 'actions': [[.002, 0, 0, 0, 0, 0, 1, .4]] * 50}
        self.assertTrue(self.session.accept_model_reply(reply))
        self.assertIsNotNone(self.session.deferred_model_reply)
        for _ in range(4):
            self.tick()
        self.assertEqual(self.session.mode.committed, 6)
        self.assertIsNone(self.session.deferred_model_reply)
        self.assertEqual(len(self.session.mode.actions), 49)
        self.assertAlmostEqual(self.session.command_pose[0, 3], .306)
        self.assertAlmostEqual(self.session.mode.actions[0][0], .002)

    def test_handover_discards_partial_model_target_before_human_start(self):
        self.tick()
        self.session.change('human')
        self.tick()
        self.assertEqual(len(self.samples), 1)
        self.assertIsNone(self.session.model_motion)
        self.assertIsNotNone(self.robot.original_teleop)


if __name__ == '__main__':
    unittest.main()
