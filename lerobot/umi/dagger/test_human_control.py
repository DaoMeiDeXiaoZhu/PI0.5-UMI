"""Trajectory continuity, timing and noise tests without SDK or robot sockets."""
import json
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

from human_control import HumanController


class LinearKinematics:
    joint_limits = {'lower': np.full(7, -np.pi), 'upper': np.full(7, np.pi)}

    def fkine(self, q, unit='degrees'):
        pose = np.eye(4)
        pose[:3, 3] = [.3, 0, .35] + np.asarray(q[:3]) * .01
        pose[:3, :3] = Rotation.from_rotvec(np.radians(q[3:6])).as_matrix()
        return pose

    def jacobian(self, q, unit='degrees'):
        jacobian = np.eye(6, 7)
        jacobian[:3, :3] *= .01 * 180. / np.pi
        return jacobian


class HumanControlTests(unittest.TestCase):
    def setUp(self):
        self.cfg = json.loads(Path(__file__).with_name('config.json').read_text())
        self.cfg['human_control'].update(mode='continuous', hz=100., max_control_gap_seconds=.04)
        self.kinematics = LinearKinematics()
        self.planner = HumanController(self.kinematics, np.zeros(7), self.cfg)

    def test_motion_limits_and_tracking_of_step(self):
        target = self.kinematics.fkine(np.zeros(7))
        target[0, 3] += .03
        measured = np.zeros(7)
        commands, acceleration = [], []
        for _ in range(300):
            q, pose = self.planner.propose(target, measured, .01)
            self.planner.commit()
            commands.append(q.copy())
            acceleration.append(self.planner.acceleration.copy())
            measured += .4 * (q - measured)
        self.assertLess(np.linalg.norm(pose[:3, 3] - target[:3, 3]), .001)
        velocity = np.diff(commands, axis=0) / .01
        self.assertLessEqual(np.max(np.abs(velocity)), 60. + 1e-8)
        self.assertLessEqual(np.max(np.abs(acceleration)), 300. + 1e-8)
        self.assertLessEqual(np.max(np.abs(np.diff(acceleration, axis=0))) / .01, 10000. + 1e-6)
        self.assertLessEqual(np.max(np.abs(np.diff(commands, axis=0))), .6 + 1e-8)

    def test_stationary_hand_noise_does_not_create_commands(self):
        target = self.kinematics.fkine(np.zeros(7))
        for i in range(100):
            target[0, 3] = .3 + np.sin(i) * .0001
            q, _ = self.planner.propose(target, np.zeros(7), .01)
            self.planner.commit()
            np.testing.assert_allclose(q, np.zeros(7), atol=1e-12)

    def test_no_commit_means_no_advance_and_stale_cycle_is_rejected(self):
        target = self.kinematics.fkine(np.zeros(7))
        target[0, 3] += .01
        q, _ = self.planner.propose(target, np.zeros(7), .01)
        self.assertGreater(q[0], 0.)
        np.testing.assert_array_equal(self.planner.q, np.zeros(7))
        with self.assertRaisesRegex(RuntimeError, 'too late'):
            self.planner.propose(target, np.zeros(7), .1)

    def test_tracking_error_fails_before_proposal_commit(self):
        target = self.kinematics.fkine(np.zeros(7))
        with self.assertRaisesRegex(RuntimeError, 'tracking error'):
            self.planner.propose(target, np.full(7, 10.), .01)
        np.testing.assert_array_equal(self.planner.q, np.zeros(7))

    def test_failed_sdk_send_does_not_commit_and_pause_discards_trajectory(self):
        from hardware import Robot
        robot = Robot.__new__(Robot)
        robot.cfg, robot.kinematics = self.cfg, self.kinematics
        robot.servo_open, robot.servo = True, 1
        target = self.kinematics.fkine(np.zeros(7))
        target[0, 3] += .02
        robot.sdk = SimpleNamespace(SUCCESS=0, set_servoJ_pos=lambda *args: -1,
                                    close_servoJ=lambda *args: 0)
        with self.assertRaisesRegex(RuntimeError, 'RECEIVE_FAILED'):
            robot.send_human(target, np.zeros(7), .01)
        np.testing.assert_array_equal(robot.human_controller.q, np.zeros(7))
        robot.sdk.set_servoJ_pos = lambda *args: 0
        q, pose = robot.send_human(target, np.zeros(7), .01)
        np.testing.assert_allclose(pose, self.kinematics.fkine(q))
        robot.pause()
        self.assertIsNone(robot.human_controller)
        self.assertIsNone(robot.last_sent_q)

    def test_stationary_near_joint_limit_has_no_nullspace_drift(self):
        start = np.zeros(7)
        start[-1] = 170.
        planner = HumanController(self.kinematics, start, self.cfg)
        target = self.kinematics.fkine(start)
        q, _ = planner.propose(target, start, .01)
        np.testing.assert_allclose(q, start)

    def test_slow_plant_reduces_progress_without_violating_tracking_limit(self):
        target = self.kinematics.fkine(np.zeros(7))
        target[0, 3] += .1
        measured = np.zeros(7)
        minimum_progress, maximum_error = 1., 0.
        for _ in range(600):
            q, _ = self.planner.propose(target, measured, .01)
            self.planner.commit()
            minimum_progress = min(minimum_progress, self.planner.metrics['progress_scale'])
            maximum_error = max(maximum_error, float(np.max(np.abs(q - measured))))
            measured += (1. - np.exp(-.01 / .15)) * (q - measured)
        self.assertLess(minimum_progress, .9)
        self.assertLess(maximum_error, 2.)
        self.assertLess(np.linalg.norm(self.kinematics.fkine(measured)[:3, 3] - target[:3, 3]), .002)

    def test_real_urdf_downward_motion_preserves_cartesian_direction(self):
        import sys
        base = Path(__file__).resolve().parents[1] / '22.07/TCB_SDK/example'
        sys.path.insert(0, str(base))
        from tl_kinematics import RobotKinematics
        kinematics = RobotKinematics(str(base / '../models/TCB710_06N_urdf/urdf/TCB710_06N_urdf.urdf'),
                                    'tl_robot_link0', 'tl_robot_link_end', publish_ik_values=False)
        measured = np.array([-2.8784, 13.3141, 2.8125, -62.2636, 1.0863, 11.0749, -3.3337])
        initial = kinematics.fkine(measured)
        target = initial.copy()
        target[2, 3] -= .01
        planner = HumanController(kinematics, measured, self.cfg)
        for _ in range(20):
            q, pose = planner.propose(target, measured, .01)
            planner.commit()
            self.assertLessEqual(pose[2, 3], initial[2, 3] + .0001)
            measured += .4 * (q - measured)
        self.assertLess(pose[2, 3], initial[2, 3] - .002)

    def test_governor_reserves_braking_distance_before_measured_error_grows(self):
        target = self.kinematics.fkine(np.zeros(7))
        target[0, 3] += .1
        self.planner.velocity[0] = 10.
        self.planner.propose(target, np.zeros(7), .01)
        self.assertEqual(self.planner.metrics['tracking_error_deg'], 0.)
        self.assertGreater(self.planner.metrics['tracking_with_braking_deg'], .35)
        self.assertLess(self.planner.metrics['progress_scale'], 1.)

    def test_fixed_delay_with_speed_cap_does_not_exhaust_tracking_margin(self):
        target = self.kinematics.fkine(np.zeros(7))
        target[0, 3] += .1
        measured = np.zeros(7)
        history = []
        for _ in range(1000):
            q, _ = self.planner.propose(target, measured, .01)
            self.planner.commit()
            history.append(q.copy())
            delayed = history[-16] if len(history) > 15 else np.zeros(7)
            measured += np.clip(.4 * (delayed - measured), -.18, .18)
            self.assertLess(np.max(np.abs(q - measured)), 2.)
        self.assertLess(np.linalg.norm(self.kinematics.fkine(measured)[:3, 3] - target[:3, 3]), .002)


if __name__ == '__main__':
    unittest.main()
