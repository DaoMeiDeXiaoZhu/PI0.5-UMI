"""Policy observations share the legacy training contract; no hardware imports."""
from core import pose_vector
import numpy as np


def policy_state(anchor, sent_pose, encoder_angle):
    # Rigid inverse avoids a general BLAS/LAPACK inversion in the servo loop.
    inverse_rotation = anchor[:3, :3].T
    relative = np.eye(4)
    relative[:3, :3] = inverse_rotation @ sent_pose[:3, :3]
    relative[:3, 3] = inverse_rotation @ (sent_pose[:3, 3] - anchor[:3, 3])
    return np.r_[pose_vector(relative), encoder_angle]


def synchronized_values(histories, camera_keys, now, ros_now, max_age, max_skew, camera_skew):
    """Newest valid camera pair, then nearest telemetry. Never extrapolate."""
    if (len(camera_keys) != 2 or not all(np.isfinite(v) and v > 0 for v in (max_age, max_skew, camera_skew))
            or camera_skew > max_skew):
        raise ValueError('Invalid sensor synchronization limits')
    required = [*camera_keys, 'pose', 'hand', 'gripper']
    fresh = {key: [v for v in histories.get(key, ())
                   if 0 <= now - v[0] <= max_age and 0 <= ros_now - v[1] <= max_age]
             for key in required}
    if any(not fresh[key] for key in required):
        details = []
        for key in required:
            if fresh[key]:
                continue
            if not histories.get(key):
                details.append(f'{key}: never_received')
            else:
                latest = histories[key][-1]
                details.append(f'{key}: receive_age={now-latest[0]:.3f}s, stamp_age={ros_now-latest[1]:.3f}s')
        raise RuntimeError('Missing/stale synchronized sensor input: ' + '; '.join(details)
                           + f'; limit={max_age:.3f}s')
    left, right = camera_keys
    candidates = sorted(((a, b) for a in fresh[left] for b in fresh[right]
                         if abs(a[1] - b[1]) <= camera_skew),
                        key=lambda pair: min(pair[0][1], pair[1][1]), reverse=True)
    for a, b in candidates:
        reference = (a[1] + b[1]) / 2
        selected = {left: a, right: b}
        selected.update({k: min(fresh[k], key=lambda v: abs(v[1] - reference))
                         for k in ('pose', 'hand', 'gripper')})
        stamps = [v[1] for v in selected.values()]
        if max(stamps) - min(stamps) <= max_skew:
            return selected, reference, max(stamps) - min(stamps)
    raise RuntimeError('No synchronized sensor bundle within configured timestamp skew')
