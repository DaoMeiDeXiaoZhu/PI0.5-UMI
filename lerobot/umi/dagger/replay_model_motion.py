"""Replay saved model deltas through URDF IK; no ROS graph or robot SDK.

Recorded predictions belong to the old closed-loop observations. Reusing them
with another executor is a regression check, not a new success-rate evaluation.
"""
import argparse
import contextlib
import io
import json
from pathlib import Path
from episode_io import load_rows
import sys

import numpy as np

from core import ModelHeightGuard, delta_action, pose_matrix
from model_motion import ModelMotion


def replay(episode, cfg):
    base = Path(__file__).resolve().parents[1] / '22.07/TCB_SDK/example'
    sys.path.insert(0, str(base))
    from tl_kinematics import RobotKinematics
    kin = RobotKinematics(str(base / '../models/TCB710_06N_urdf/urdf/TCB710_06N_urdf.urdf'),
                          'tl_robot_link0', 'tl_robot_link_end', publish_ik_values=False)
    rows = load_rows(episode)
    rows = [r for r in rows if not r['intervention']]
    segments = []
    for generation in sorted({r['generation'] for r in rows}):
        segment = [r for r in rows if r['generation'] == generation]
        q = np.asarray(segment[0]['joint_degrees'])
        measured = kin.fkine(q)
        motion, guard = ModelMotion(kin, measured, q, cfg), ModelHeightGuard(cfg)
        elapsed, complete, samples, maximum_step, failure = 0., 0, 0, 0., None
        previous = q.copy()
        for index, row in enumerate(segment):
            action = delta_action(pose_matrix(row['command_reference_pose']),
                                  pose_matrix(row['desired_target_pose']), row['action'][7])
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    packet = motion.prepare(action, measured, guard, elapsed)
                for step in range(packet['steps']):
                    q = motion.sample()
                    maximum_step = max(maximum_step, float(np.max(np.abs(q - previous))))
                    samples += 1
                    motion.acknowledge(elapsed)
                    elapsed += motion.period
                    previous = q.copy()
                measured = kin.fkine(q)
                complete += 1
            except (ValueError, RuntimeError) as exc:
                failure = {'source_frame_index': index, 'reason': str(exc)}
                break
        segments.append(dict(generation=generation, recorded_waypoints=len(segment),
            completed_waypoints=complete, servo_samples=samples, simulated_seconds=elapsed,
            max_adjacent_sample_deg=maximum_step, stopped=failure))
    return dict(episode=str(episode), real_hardware_connected=False,
                uses_recorded_old_policy_predictions=True, segments=segments)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--episode', type=Path, required=True)
    parser.add_argument('--config', type=Path, default=Path(__file__).with_name('config.json'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = replay(args.episode, json.loads(args.config.read_text()))
    encoded = json.dumps(result, ensure_ascii=False, indent=2) + '\n'
    args.output.write_text(encoded)
    print(encoded)
