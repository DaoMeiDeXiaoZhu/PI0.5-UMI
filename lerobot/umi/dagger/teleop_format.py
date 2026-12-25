"""The existing teleop observation/action contract, without ROS or SDK calls."""
import numpy as np
from scipy.spatial.transform import Rotation

from core import pose_matrix, pose_vector


def write_teleop_fields(data, eef, joints, task, instructions):
    """Original teleop root fields; videos are filled by the caller."""
    data.create_dataset('eef_pose', data=eef)
    data.create_dataset('joint', data=joints)
    data.create_dataset('language_instruction', data=task)
    data.create_dataset('instruction', data=str(instructions))
    for name in ('Lidar', 'PointCloudData', 'hand/left', 'hand/right'):
        data.create_dataset(name, data=0.)
    for name in ('start_index', 'keyframes', 'cameraDepth/gray_pikaDepthCamera'):
        data.create_dataset(name, data=0)
    data.create_dataset('cmd_vel', data=[0, 0])


def teleop_arrays(rows):
    # TL_arm_control_teleop_node._joint_angle_timer publishes the last sent
    # joints (radians) and their FK, not the delayed measured robot joints.
    pose = np.asarray([r['command_target_pose'] for r in rows], dtype=float)
    grip = np.asarray([r['eef_pose'][7] for r in rows], dtype=float)
    joints = np.asarray([r['command_joint_degrees'] for r in rows], dtype=float)
    if (pose.shape != (len(rows), 7) or joints.shape != (len(rows), 7) or
            not all(np.isfinite(x).all() for x in (pose, grip, joints))):
        raise ValueError('Invalid teleop pose/joint/encoder data')
    eef = np.zeros((len(rows), 14), dtype=np.float32)
    eef[:, :3] = pose[:, :3]
    eef[:, 3:6] = Rotation.from_quat(pose[:, 3:7]).as_euler('xyz')
    eef[:, 6] = grip
    joint = np.column_stack((np.radians(joints), grip)).astype(np.float32)
    return eef, joint


def training_frames(rows, task_anchor=None):
    """Same t0-relative state / current-to-next action as the old converter."""
    eef, _ = teleop_arrays(rows)
    transforms = []
    for row in eef:
        T = np.eye(4)
        T[:3, :3] = Rotation.from_euler('xyz', row[3:6]).as_matrix()
        T[:3, 3] = row[:3]
        transforms.append(T)
    # A DAgger correction starts midway through the original task. Preserve
    # that task's t0, rather than silently reanchoring at the intervention.
    anchor_inverse = np.linalg.inv(pose_matrix(task_anchor) if task_anchor is not None else transforms[0])
    previous_quat = None
    for i in range(len(rows) - 1):
        state = np.r_[pose_vector(anchor_inverse @ transforms[i]), eef[i, 6]]
        if previous_quat is not None and np.dot(state[3:7], previous_quat) < 0:
            state[3:7] *= -1
        previous_quat = state[3:7].copy()
        action = np.r_[pose_vector(np.linalg.inv(transforms[i]) @ transforms[i + 1]), eef[i + 1, 6]]
        yield rows[i], state.astype(np.float32), action.astype(np.float32)
