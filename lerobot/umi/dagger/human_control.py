"""Continuous local Cartesian tracking, independent of ROS and the robot SDK.

The planner advances from the last successful command, never an IK branch or a
queue of old hand poses. A proposal becomes state only after SDK acknowledgement.
"""
import numpy as np
from scipy.spatial.transform import Rotation


class HumanController:
    def __init__(self, kinematics, measured_q, cfg):
        self.kinematics = kinematics
        self.cfg = cfg
        self.settings = cfg['human_control']
        self.q = np.asarray(measured_q, dtype=float).copy()
        self.posture_reference = self.q.copy()
        self.velocity = np.zeros_like(self.q)
        self.acceleration = np.zeros_like(self.q)
        self._proposal = None
        for key in ('hz', 'gain', 'damping', 'max_linear_velocity_m_s',
                    'max_angular_velocity_deg_s', 'max_joint_velocity_deg_s',
                    'max_joint_acceleration_deg_s2', 'max_joint_jerk_deg_s3',
                    'max_control_gap_seconds', 'velocity_filter_omega'):
            if not np.isfinite(self.settings[key]) or self.settings[key] <= 0:
                raise ValueError(f'Invalid human control setting: {key}')
        if not (0 < self.settings['tracking_slowdown_start_deg']
                < self.settings['tracking_slowdown_stop_deg'] < cfg['max_joint_step_deg']):
            raise ValueError('Invalid human tracking slowdown thresholds')

    @staticmethod
    def bound_norm(vector, limit):
        return vector * min(1., limit / max(float(np.linalg.norm(vector)), 1e-12))

    def propose(self, target, measured_q, dt):
        self._proposal = None
        s = self.settings
        if not np.isfinite(dt) or dt <= 0 or dt > s['max_control_gap_seconds']:
            raise RuntimeError(f'Human control cycle too late: {dt:.4f}s; paused')
        if not np.isfinite(target).all() or not np.isfinite(measured_q).all():
            raise ValueError('Nonfinite human control input')
        current = self.kinematics.fkine(self.q, unit='degrees')
        error_p = target[:3, 3] - current[:3, 3]
        error_r = Rotation.from_matrix(target[:3, :3] @ current[:3, :3].T).as_rotvec()
        # A small deadband rejects submillimetre tracking noise, without a pose
        # averaging window that would delay deliberate hand movement.
        if np.linalg.norm(error_p) < s['position_deadband_m']:
            error_p[:] = 0.
        if np.linalg.norm(error_r) < np.radians(s['rotation_deadband_deg']):
            error_r[:] = 0.
        linear = self.bound_norm(s['gain'] * error_p, s['max_linear_velocity_m_s'])
        # Begin slowing before a height boundary; do not wait for a position
        # overshoot to cancel an upward/downward velocity.
        clearance_down = max(current[2, 3] - self.cfg['min_z_m'] - .002, 0.)
        clearance_up = max(self.cfg['max_z_m'] - current[2, 3] - .002, 0.)
        linear[2] = np.clip(linear[2], -np.sqrt(.6 * clearance_down), np.sqrt(.6 * clearance_up))
        twist = np.r_[linear,
                      self.bound_norm(s['gain'] * error_r, np.radians(s['max_angular_velocity_deg_s']))]
        jacobian = self.kinematics.jacobian(self.q, unit='degrees')
        # Existing kinematics exposes a LOCAL_WORLD_ALIGNED Jacobian; rotate the
        # base-frame task velocity into world coordinates for nonidentity bases.
        if hasattr(self.kinematics, 'base_frame_id'):
            rotation = self.kinematics.data.oMf[self.kinematics.base_frame_id].rotation
            twist = np.r_[rotation @ twist[:3], rotation @ twist[3:]]
        weights = np.diag([1., 1., 1., .2, .2, .2])
        jacobian = weights @ jacobian
        twist = weights @ twist
        limits = self.kinematics.joint_limits
        lower, upper = np.degrees(limits['lower']), np.degrees(limits['upper'])
        clearance = np.minimum(self.q - lower, upper - self.q)
        mobility = np.clip(clearance / 15., .02, 1.) ** 2
        inverse = (mobility[:, None] * jacobian.T) @ np.linalg.solve(
            (jacobian * mobility) @ jacobian.T + s['damping'] ** 2 * np.eye(6), np.eye(6))
        # Keep the redundant seventh joint near the handover posture, with a
        # nullspace bias away from limits, instead of drifting into a hard stop.
        repel = np.maximum(15. - (self.q - lower), 0.) - np.maximum(15. - (upper - self.q), 0.)
        posture_velocity = np.radians(.5 * (self.posture_reference - self.q) + 2. * repel)
        if not np.any(twist):
            posture_velocity[:] = 0.  # No posture drift when the hand is still.
        wanted = np.degrees(inverse @ twist + (np.eye(len(self.q)) - inverse @ jacobian) @ posture_velocity)
        tracking = float(np.max(np.abs(self.q - measured_q)))
        # Reserve room for the velocity already in flight to brake under both
        # acceleration and jerk limits. Current error alone reacts too late.
        braking_distance = self.velocity ** 2 / (2. * s['max_joint_acceleration_deg_s2'])
        braking_distance += np.abs(self.velocity) * s['max_joint_acceleration_deg_s2'] / s['max_joint_jerk_deg_s3']
        reserved_tracking = float(np.max(np.abs(self.q - measured_q) + braking_distance))
        progress = float(np.clip((s['tracking_slowdown_stop_deg'] - reserved_tracking) /
                                (s['tracking_slowdown_stop_deg'] - s['tracking_slowdown_start_deg']), 0., 1.))
        wanted *= progress
        self.metrics = {'tracking_error_deg': tracking, 'progress_scale': progress,
                        'tracking_with_braking_deg': reserved_tracking}
        # Leave braking headroom while acceleration ramps to zero under jerk limits.
        wanted *= min(1., .8 * s['max_joint_velocity_deg_s'] / max(float(np.max(np.abs(wanted))), 1e-12))
        # Scale whole vectors. Per-joint clipping changes their ratios and can
        # turn a requested downward Cartesian move into a transient upward move.
        # Critically damped velocity filter. A bang-bang acceleration target
        # retains acceleration after the progress governor asks for zero speed.
        omega = s['velocity_filter_omega']
        jerk_step = (omega ** 2 * (wanted - self.velocity) - 2. * omega * self.acceleration) * dt
        jerk_step *= min(1., s['max_joint_jerk_deg_s3'] * dt /
                         max(float(np.max(np.abs(jerk_step))), 1e-12))
        proposed_accel = self.acceleration + jerk_step
        if np.max(np.abs(proposed_accel)) > s['max_joint_acceleration_deg_s2']:
            # The same scalar adjustment preserves ratios and bounds jerk too.
            factor = 1.
            for old, change in zip(self.acceleration, jerk_step):
                if change > 0:
                    factor = min(factor, (s['max_joint_acceleration_deg_s2'] - old) / change)
                elif change < 0:
                    factor = min(factor, (-s['max_joint_acceleration_deg_s2'] - old) / change)
            jerk_step *= max(0., factor)
        acceleration = self.acceleration + jerk_step
        velocity = self.velocity + acceleration * dt
        if np.max(np.abs(velocity)) > s['max_joint_velocity_deg_s'] + 1e-9:
            # Do not hard-clip a saturated velocity, which creates an acceleration
            # discontinuity. Slow this proposal and preserve derivatives instead.
            raise RuntimeError('Human trajectory velocity limit reached; paused')
        q = self.q + velocity * dt
        if (not np.isfinite(q).all() or np.any(np.radians(q) < limits['lower'])
                or np.any(np.radians(q) > limits['upper'])):
            raise RuntimeError('Human trajectory reaches a joint limit; paused')
        if (np.max(np.abs(q - measured_q)) > self.cfg['max_joint_step_deg']
                or np.max(np.abs(q - self.q)) > self.cfg['max_joint_step_deg']):
            error = np.abs(q - measured_q)
            j = int(np.argmax(error))
            raise RuntimeError(f'Human joint tracking error exceeds configured limit: '
                               f'J{j + 1}, error={error[j]:.3f}deg, '
                               f'limit={self.cfg["max_joint_step_deg"]:.3f}deg, '
                               f'previous_error={tracking:.3f}deg, progress={progress:.3f}; paused')
        pose = self.kinematics.fkine(q, unit='degrees')
        if (np.linalg.norm(pose[:3, 3] - current[:3, 3]) > self.cfg['max_translation_step_m']
                or np.degrees(Rotation.from_matrix(current[:3, :3].T @ pose[:3, :3]).magnitude())
                > self.cfg['max_rotation_step_deg']):
            raise RuntimeError('Human trajectory Cartesian step limit reached; paused')
        if not self.cfg['min_z_m'] <= pose[2, 3] <= self.cfg['max_z_m']:
            raise RuntimeError('Human trajectory reaches height boundary; paused')
        self._proposal = q.copy(), velocity, acceleration
        return q, pose

    def commit(self):
        if self._proposal is None:
            raise RuntimeError('No human trajectory proposal to commit')
        self.q, self.velocity, self.acceleration = self._proposal
        self._proposal = None
