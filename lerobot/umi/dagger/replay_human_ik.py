"""Offline recorded-target IK comparison. Never connects to ROS or robot SDK."""
import argparse
import contextlib
import io
import json
from pathlib import Path
from episode_io import load_rows
import sys
import threading
import time

import numpy as np

from core import pose_matrix
from teleop_ik import BudgetedIK


def replay(episode, report):
    base = Path(__file__).resolve().parents[1] / '22.07/TCB_SDK'
    sys.path.insert(0, str(base / 'example'))
    from tl_kinematics import RobotKinematics
    model = RobotKinematics(str(base/'models/TCB710_06N_urdf/urdf/TCB710_06N_urdf.urdf'),
                            'tl_robot_link0', 'tl_robot_link_end', publish_ik_values=False)
    cfg = json.loads(Path(__file__).with_name('config.json').read_text())
    solver = BudgetedIK(model, threading.Event(), cfg['human_control'])
    rows = load_rows(episode)
    lower, upper = np.degrees(model.joint_limits['lower']), np.degrees(model.joint_limits['upper'])

    def valid(q, seed):
        return q is not None and np.isfinite(q).all() and np.all(q >= lower) and np.all(q <= upper) and np.all(abs(q-seed) <= 40)

    human = [i for i, r in enumerate(rows) if r['intervention'] and 'desired_target_pose' in r]
    gaps = [i for i in human if i and rows[i-1]['intervention'] and rows[i]['timestamp']-rows[i-1]['timestamp'] > .1]
    indices = set(human[::20])
    for i in gaps:
        indices.update(j for j in range(i-2, i+2) if j in human)
    comparison = []
    rng = np.random.default_rng(0)
    for i in sorted(indices):
        seed = np.array(rows[i-1 if i else i]['command_joint_degrees'])
        target = pose_matrix(rows[i]['desired_target_pose'])
        target[0, 3] += .005  # Original teleop world correction.
        started = time.monotonic()
        with contextlib.redirect_stdout(io.StringIO()):
            old = model.ikine(target, seed)
            for _ in range(50):
                if valid(old, seed):
                    break
                old = model.ikine(target, seed + rng.uniform(-5, 5, len(seed)))
        old_seconds = time.monotonic()-started
        solver.begin({})
        started = time.monotonic()
        new = None
        for _ in range(51):
            new = solver.ikine(target, seed)
            if valid(new, seed):
                break
        comparison.append(dict(index=i, legacy_seconds=old_seconds, bounded_seconds=time.monotonic()-started,
            legacy_solved=bool(valid(old, seed)), bounded_solved=bool(valid(new, seed)),
            diagnostics=dict(solver.stats)))
    def summarize(name):
        timings = np.array([r[name+'_seconds'] for r in comparison])
        return dict(targets=len(timings), solved=sum(r[name+'_solved'] for r in comparison),
            median_ms=float(np.median(timings)*1000), p95_ms=float(np.percentile(timings,95)*1000),
            max_ms=float(timings.max()*1000), over_100ms=int(sum(timings>.1)))
    output = dict(episode=str(episode), offline_only=True,
        limitation='Only recorded successful-command targets available; missing hand poses cannot be replayed. Not robot motion validation.',
        legacy=summarize('legacy'), bounded=summarize('bounded'), targets=comparison)
    with report.open('x') as stream:
        json.dump(output, stream, indent=2)
    print(json.dumps({k:output[k] for k in ('legacy','bounded')}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--episode', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    replay(args.episode, args.report)
