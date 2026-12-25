#!/usr/bin/env python3
"""Replay recorded hand targets through URDF kinematics, never the robot SDK.

The plant is a synthetic first-order joint response. This measures planner
behavior and CPU cost; it is not evidence of real controller stability.
"""
import argparse
import json
import sys
import time
from pathlib import Path
from episode_io import load_rows

import numpy as np

from core import pose_matrix
from human_control import HumanController


def replay(episode, cfg, plant_lag=.02, hold_seconds=1., plant_delay=0., max_plant_velocity=None):
    base = Path(__file__).resolve().parents[1] / '22.07/TCB_SDK/example'
    sys.path.insert(0, str(base))
    from tl_kinematics import RobotKinematics
    kinematics = RobotKinematics(str(base / '../models/TCB710_06N_urdf/urdf/TCB710_06N_urdf.urdf'),
                                'tl_robot_link0', 'tl_robot_link_end', publish_ik_values=False)
    rows = load_rows(episode)
    rows = [row for row in rows if row['intervention'] and 'desired_target_pose' in row]
    results = []
    dt = 1. / cfg['human_control']['hz']
    for generation in sorted({row['generation'] for row in rows}):
        segment = [row for row in rows if row['generation'] == generation]
        measured = np.asarray(segment[0]['joint_degrees'], dtype=float)
        planner = HumanController(kinematics, measured, cfg)
        initial_measured = measured.copy()
        delay_ticks = int(round(plant_delay / dt))
        stamps = np.array([row['timestamp'] - segment[0]['timestamp'] for row in segment])
        errors, commands, velocity, acceleration, durations = [], [], [], [], []
        failure = None
        for elapsed in np.arange(0., stamps[-1] + hold_seconds + dt / 2, dt):
            i = min(int(np.searchsorted(stamps, elapsed, side='right')) - 1, len(segment) - 1)
            target = pose_matrix(segment[max(i, 0)]['desired_target_pose'])
            try:
                started = time.perf_counter()
                q, pose = planner.propose(target, measured, dt)
                planner.commit()
                durations.append(time.perf_counter() - started)
            except (RuntimeError, ValueError) as exc:
                failure = {'elapsed_seconds': float(elapsed), 'reason': str(exc)}
                break
            errors.append(float(np.linalg.norm(target[:3, 3] - pose[:3, 3])))
            commands.append(q.copy())
            velocity.append(planner.velocity.copy())
            acceleration.append(planner.acceleration.copy())
            delayed = commands[-1 - delay_ticks] if len(commands) > delay_ticks else initial_measured
            movement = (1. - np.exp(-dt / plant_lag)) * (delayed - measured)
            if max_plant_velocity is not None:
                movement = np.clip(movement, -max_plant_velocity * dt, max_plant_velocity * dt)
            measured += movement
        result = {'generation': generation, 'recorded_seconds': float(stamps[-1]),
                  'hold_final_target_seconds': hold_seconds, 'simulated_seconds': len(commands) * dt,
                  'pause': failure}
        if len(commands) > 1:
            result.update(
                tracking_error_mm_p50_p95_max=(np.quantile(errors, [.5, .95, 1]) * 1000).tolist(),
                adjacent_command_max_deg=float(np.max(np.abs(np.diff(commands, axis=0)))),
                velocity_max_deg_s=float(np.max(np.abs(velocity))),
                acceleration_max_deg_s2=float(np.max(np.abs(acceleration))),
                jerk_max_deg_s3=float(np.max(np.abs(np.diff(acceleration, axis=0))) / dt),
                compute_ms_p50_p95_max=(np.quantile(durations, [.5, .95, 1]) * 1000).tolist())
        results.append(result)
    return {'episode': str(episode), 'plant_lag_seconds': plant_lag,
            'plant_delay_seconds': plant_delay, 'max_plant_velocity_deg_s': max_plant_velocity,
            'real_hardware_connected': False, 'simulated_only': True, 'segments': results}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--episode', type=Path, required=True)
    parser.add_argument('--config', type=Path, default=Path(__file__).with_name('config.json'))
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    report = replay(args.episode, json.loads(args.config.read_text()))
    encoded = json.dumps(report, ensure_ascii=False, indent=2) + '\n'
    if args.output:
        with args.output.open('x') as output:
            output.write(encoded)
    print(encoded)
