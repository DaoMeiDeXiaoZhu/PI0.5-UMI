"""Cumulative model waypoints with interruptible servoJ interpolation.

No SDK calls or sleeps. A waypoint is committed only after every sample has
been acknowledged by the caller. Main-loop pedal/sensor checks run between
samples, unlike a blocking interpolation loop.
"""
import math
import time

import numpy as np

from core import pose_matrix, validate_action


class ModelMotion:
    def __init__(self, kinematics, pose, joints, cfg):
        self.kinematics = kinematics
        self.cfg = cfg
        self.pose = pose.copy()
        self.joints = np.asarray(joints, dtype=float).copy()
        self.pending = None
        self.last_sample = None
        self.period = float(cfg['model_execution']['servo_period_seconds'])
        self.min_steps = int(cfg['model_execution']['interpolation_steps'])
        if not .005 <= self.period <= .02 or not 1 <= self.min_steps <= 20:
            raise ValueError('Invalid model interpolation settings')
        maximum = cfg['model_execution'].get('max_waypoint_seconds')
        if maximum is not None and (not math.isfinite(maximum) or maximum < self.min_steps * self.period):
            raise ValueError('Waypoint time budget is shorter than the minimum interpolation')
        budget = cfg['model_execution'].get('ik_budget_seconds', .028)
        if not math.isfinite(budget) or budget <= 0:
            raise ValueError('Invalid model IK time budget')
        self.timing_policy = cfg['model_execution'].get('timing_policy', 'strict')
        self.hard_limit = cfg['model_execution'].get('max_velocity_limited_waypoint_seconds', .75)
        self.execution_slack = cfg['model_execution'].get('execution_slack_seconds', .05)
        self.height_margin = float(cfg.get('model_height_guard', {}).get('ik_margin_m', 0.))
        if not math.isfinite(self.height_margin) or not 0 <= self.height_margin <= .002:
            raise ValueError('Invalid model IK height margin')
        max_gap = cfg['model_execution'].get('max_servo_gap_seconds')
        if max_gap is not None and (not math.isfinite(max_gap) or max_gap <= 0):
            raise ValueError('Invalid servo progress watchdog gap')
        if (self.timing_policy not in ('strict', 'velocity_limited')
                or not math.isfinite(self.hard_limit) or not .05 <= self.hard_limit <= 2.
                or not math.isfinite(self.execution_slack) or not 0 <= self.execution_slack <= .2):
            raise ValueError('Invalid waypoint watchdog settings')

    def prepare(self, action, measured, guard, now, cancelled=None):
        if self.pending is not None:
            raise RuntimeError('Previous model waypoint is not complete')
        action = validate_action(action)
        desired = self.pose @ pose_matrix(action[:7])
        target, clipped = guard.apply(measured, desired, now)
        # Keep the original clamped cumulative target. Only the numerical IK
        # goal is inset: the solver accepts millimetre-scale position error.
        ik_target = target.copy()
        if guard.target_policy == 'clip' and self.height_margin:
            ik_target[2, 3] = np.clip(target[2, 3], guard.lower + self.height_margin,
                                    guard.upper - self.height_margin)
        # Solve the full cumulative target. Never replace it with a fraction
        # of a measured-pose step and then consume the full model action.
        q = None
        limits = self.kinematics.joint_limits
        rng = np.random.default_rng()
        started = time.monotonic()
        budget = self.cfg['model_execution'].get('ik_budget_seconds', .028)
        for attempt in range(51):  # Original controller: seed + 50 IK retries.
            if time.monotonic() - started > budget:
                raise RuntimeError('Model IK exceeded time budget; no target sent')
            if cancelled is not None and cancelled():
                raise InterruptedError('模型逆解期间收到踏板操作，未发送新目标')
            seed = self.joints if attempt == 0 else self.joints + rng.uniform(-5., 5., 7)
            candidate = self.kinematics.ikine(ik_target.copy(), seed.copy())
            if time.monotonic() - started > budget:
                raise RuntimeError('Model IK exceeded time budget; no target sent')
            if candidate is None or np.shape(candidate) != (7,) or not np.isfinite(candidate).all():
                continue
            candidate = np.round(candidate, 4)
            rad = np.radians(candidate)
            if np.any(rad < limits['lower']) or np.any(rad > limits['upper']):
                continue
            if np.max(np.abs(candidate - self.joints)) > 40.:
                continue
            q = candidate
            break
        if q is None:
            raise RuntimeError('Model full-target IK failed; no shortened action sent')
        velocity = float(self.cfg['servo_profiles']['model']['vmax'])
        # Keep the configured velocity ceiling even for larger waypoints.
        steps = max(self.min_steps, math.ceil(float(np.max(np.abs(q - self.joints))) /
                                              (velocity * self.period)))
        # Preflight the SAME rounded joint samples used for dispatch. A clipped
        # endpoint alone cannot guarantee a safe joint-space interpolation.
        height_hold = False
        for index in range(steps):
            if cancelled is not None and cancelled():
                raise InterruptedError('模型高度检查期间收到踏板操作，未发送新目标')
            sample = self.joints + ((index + 1) / steps) * (q - self.joints)
            pose = self.kinematics.fkine(sample, unit='degrees')
            if not np.isfinite(pose).all():
                raise RuntimeError('Nonfinite model interpolation FK; no target sent')
            if not guard.lower <= pose[2, 3] <= guard.upper:
                previous_pose = self.kinematics.fkine(self.joints, unit='degrees')
                if (guard.target_policy != 'clip' or not np.isfinite(previous_pose).all()
                        or not guard.lower <= previous_pose[2, 3] <= guard.upper):
                    raise RuntimeError('Model interpolation FK height outside workspace; no target sent')
                # Drop this unsafe waypoint, not the running inference session.
                # Acknowledge a bounded hold so RTC advances and can request a
                # lift or a different feasible direction. Never accumulate the
                # rejected downward/horizontal/rotation delta in the base pose.
                q = self.joints.copy()
                target = self.pose.copy()
                steps = self.min_steps
                clipped = height_hold = True
                break
        max_seconds = (self.hard_limit if self.timing_policy == 'velocity_limited'
                       else self.cfg['model_execution'].get('max_waypoint_seconds'))
        ik_seconds = time.monotonic() - started
        if max_seconds is not None and steps * self.period + ik_seconds > max_seconds + 1e-9:
            raise RuntimeError('Model waypoint would stretch action time scale; no target sent: '
                               f'interpolation={steps*self.period:.3f}s, IK={ik_seconds:.3f}s, '
                               f'budget={max_seconds:.3f}s, max_joint_delta={np.max(np.abs(q-self.joints)):.2f}deg')
        # A fixed nominal action period is not a physical safety boundary.
        # Keep joint velocity unchanged and let a larger feasible action finish;
        # separately stop per-sample stalls and enforce the absolute goal limit.
        execution_budget = max_seconds
        if self.timing_policy == 'velocity_limited':
            execution_budget = self.hard_limit
        self.pending = dict(desired=desired, target=target, clipped=clipped,
                            ik_target=ik_target, height_hold=height_hold,
                            gripper=float(np.clip(action[7], 0., 1.67)),
                            planned_seconds=steps*self.period,
                            expected_seconds=steps*self.period + ik_seconds + self.execution_slack,
                            execution_budget_seconds=execution_budget,
                            start=self.joints.copy(), goal=q, steps=steps, index=0)
        return self.pending

    def due(self, now):
        return self.pending is not None and (self.last_sample is None or
                                             now - self.last_sample >= self.period - 1e-9)

    def sample(self):
        p = self.pending
        return p['start'] + ((p['index'] + 1) / p['steps']) * (p['goal'] - p['start'])

    def acknowledge(self, now):
        p = self.pending
        p['index'] += 1
        self.last_sample = now
        if p['index'] != p['steps']:
            return False
        self.pose = p['target'].copy()
        self.joints = p['goal'].copy()
        self.pending = None
        return True
