#!/usr/bin/env python3
"""
从 LeRobot 数据集回放 task2 轨迹到真实机械臂。

数据集: /home/user/umidata/lerobot_tele0612_balanced_15hz
任务:   Place the basket on the table onto the shelf at the corner of the table

observation.state 格式 (8D):
  [x, y, z, qx, qy, qz, qw, gripper]
  相对于 episode t=0 帧的位姿，可直接用于 IK：
  T_target = T_robot_start @ T_state

参照 22.07/TCB_SDK/example/test61.py
"""

import os
import sys
import time
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from pathlib import Path
from scipy.spatial.transform import Rotation
from scipy.interpolate import CubicSpline
from scipy.signal import savgol_filter

import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32

current_dir = os.path.dirname(os.path.abspath(__file__))

EXAMPLE_DIR = os.path.join(current_dir, "22.07/TCB_SDK/example")
SDK_DIR     = os.path.join(EXAMPLE_DIR, "天链机器人-机械臂SDK(Python)/Python/Linux/x86/2403_SDK_x86")
sys.path.insert(0, SDK_DIR)
sys.path.insert(0, EXAMPLE_DIR)
import nrc_interface as nrc

from tl_kinematics import RobotKinematics

# ==================== 配置 ====================
DATASET_DIR   = Path("/home/user/umidata/lerobot_tele0612_balanced_15hz")
TASK2_STR     = "Place the basket on the table onto the shelf at the corner of the table"
EPISODE_INDEX = 530   # None = 自动选第一个 task2 episode；也可手动指定整数

GRIPPER_ANGLE_MAX = 1.71
GRIPPER_DIST_MAX  = 0.1

SERVO_VMAX   = [60,    60,    60,    60,    60,    60,    60   ]
SERVO_AMAX   = [3000,  3000,  3000,  3000,  3000,  3000,  3000 ]
SERVO_JMAX   = [50000, 50000, 50000, 50000, 50000, 50000, 50000]
SERVO_DT     = 0.01
INTERP_STEPS = 7


# ==================== 工具 ====================
class _GripperPublisher(Node):
    def __init__(self):
        super().__init__('lerobot_replay_gripper')
        self.pub = self.create_publisher(Float32, '/hardware/gripper_cmd', 10)

    def send(self, distance_m: float):
        msg = Float32()
        msg.data = float(distance_m)
        self.pub.publish(msg)


def _get_current_position(fd: int, coord: int) -> list:
    pos_buf = nrc.VectorDouble(7)
    ret = nrc.get_current_position(fd, coord, pos_buf)
    if ret == 0:
        return [pos_buf[i] for i in range(7)]
    return []


def state_to_matrix(state_8d: np.ndarray) -> np.ndarray:
    """8D state [x,y,z, qx,qy,qz,qw, gripper] → 4x4 齐次矩阵（忽略 gripper）"""
    T = np.eye(4)
    T[:3, :3] = Rotation.from_quat(state_8d[3:7]).as_matrix()
    T[:3, 3]  = state_8d[0:3]
    return T


# ==================== 数据集读取 ====================
def load_task2_episode(episode_index=None):
    """从 LeRobot 数据集加载一条 task2 episode 的 observation.state。
    返回 (states_Nx8, gripper_N) 。
    """
    ep_path = DATASET_DIR / 'meta' / 'episodes' / 'chunk-000' / 'file-000.parquet'
    eps = pq.read_table(ep_path).to_pandas()

    task2_eps = eps[eps['tasks'].apply(lambda x: list(x)[0]) == TASK2_STR]
    if len(task2_eps) == 0:
        raise RuntimeError(f"数据集中找不到 task2 episode: {TASK2_STR}")

    if episode_index is None:
        ep_row = task2_eps.iloc[0]
    else:
        matches = task2_eps[task2_eps['episode_index'] == episode_index]
        if len(matches) == 0:
            raise RuntimeError(f"episode_index={episode_index} 不是 task2 episode 或不存在")
        ep_row = matches.iloc[0]

    ep_idx = int(ep_row['episode_index'])
    print(f"选中 episode_index={ep_idx}，长度={int(ep_row['length'])} 帧")

    data = pd.read_parquet(DATASET_DIR / 'data' / 'chunk-000' / 'file-000.parquet')
    ep_data = data[data['episode_index'] == ep_idx].sort_values('frame_index')

    states = np.stack(ep_data['observation.state'].values)   # (N, 8)
    gripper = states[:, 7]
    return states, gripper


# ==================== 主类 ====================
class LeRobotReplayRunner:

    def __init__(self):
        self.robot_ip   = "198.51.100.15"
        self.ctrl_port  = "6001"
        self.servo_port = "7000"
        self.speed      = 30

        urdf_path = os.path.abspath(
            os.path.join(current_dir,
                         "22.07/TCB_SDK/example/models/TCB710_06N_urdf/urdf/TCB710_06N_urdf.urdf")
        )
        self.robot = RobotKinematics(
            urdf_path, "tl_robot_link0", "tl_robot_link_end", publish_ik_values=False
        )

        self.JOINT_LIMITS = np.array([
            [-180.,  180.],
            [ -90.,  110.],
            [-180.,  180.],
            [-130.,  130.],
            [-180.,  180.],
            [-120.,  120.],
            [-180.,  180.],
        ])
        self.MAX_DELTA_DEG = 40.0

    def _ik_valid(self, q, q_prev):
        in_limits   = np.all(q >= self.JOINT_LIMITS[:, 0]) and np.all(q <= self.JOINT_LIMITS[:, 1])
        continuous  = np.all(np.abs(q - q_prev) <= self.MAX_DELTA_DEG)
        return in_limits and continuous

    def calc_trajectory(self, states: np.ndarray, q_init_deg: np.ndarray,
                        ik_step=3, exec_step=1, use_spline=True):
        """
        states: (N, 8) observation.state，已是相对 t=0 的位姿
        等价关系：T_state[i] = inv(T_hdf5_start) @ T_hdf5_curr[i]
        所以目标位姿 = T_robot_start @ T_state[i]
        """
        total_points = len(states)
        q_init_deg   = np.array(q_init_deg)
        T_robot_start = self.robot.fkine(q_init_deg, unit='degrees')
        print(f"机械臂起始末端位置(m): {np.round(T_robot_start[:3, 3], 4)}")

        sparse_indices = list(range(0, total_points, ik_step))
        if sparse_indices[-1] != total_points - 1:
            sparse_indices.append(total_points - 1)
        print(f"轨迹共 {total_points} 帧，IK 采样步长={ik_step}，解算 {len(sparse_indices)} 点...")

        q_sparse_deg         = []
        sparse_indices_solved = []
        q_current_deg        = q_init_deg.copy()

        t0 = time.time()
        for idx in sparse_indices:
            T_state  = state_to_matrix(states[idx])
            T_target = T_robot_start @ T_state

            q_next_deg = self.robot.ikine(T_target, q_current_deg)
            if q_next_deg is not None and not self._ik_valid(q_next_deg, q_current_deg):
                q_next_deg = None

            if q_next_deg is None:
                rng = np.random.default_rng()
                for _ in range(200):
                    q_try = self.robot.ikine(T_target, q_current_deg + rng.uniform(-10, 10, len(q_current_deg)))
                    if q_try is not None and self._ik_valid(q_try, q_current_deg):
                        q_next_deg = q_try
                        break
                if q_next_deg is None:
                    print(f"[WARN] 帧 {idx} IK 失败，跳过")
                    continue

            q_sparse_deg.append(q_next_deg)
            sparse_indices_solved.append(idx)
            q_current_deg = q_next_deg

        print(f"稀疏 IK 完成，耗时 {time.time()-t0:.2f}s，成功 {len(q_sparse_deg)}/{len(sparse_indices)} 点")

        if len(q_sparse_deg) < 2:
            print("[ERROR] 成功解算点不足 2 个，无法插值")
            return np.array([])

        n_skipped  = len(sparse_indices) - len(q_sparse_deg)
        need_spline = (ik_step > 1 or n_skipped > 0) if use_spline is None else use_spline

        if need_spline:
            exec_indices = np.arange(0, total_points, exec_step)
            if exec_indices[-1] != total_points - 1:
                exec_indices = np.append(exec_indices, total_points - 1)
            print(f"关节空间三次样条插值，输出 {len(exec_indices)} 个执行点...")
            cs = CubicSpline(sparse_indices_solved, q_sparse_deg, axis=0)
            q_traj = cs(exec_indices)
            window_length = min(31, len(q_traj) - 1)
            if window_length % 2 == 0:
                window_length -= 1
            if window_length > 3:
                q_traj = savgol_filter(q_traj, window_length=window_length, polyorder=3, axis=0)
        else:
            q_traj = np.array(q_sparse_deg)

        return q_traj

    def run(self, episode_index=None, gripper_node=None):
        own_node = gripper_node is None
        if own_node:
            gripper_node = _GripperPublisher()

        # 加载数据
        states, gripper_traj = load_task2_episode(episode_index)

        fd_ctrl  = nrc.connect_robot(self.robot_ip, self.ctrl_port)
        fd_servo = nrc.connect_robot(self.robot_ip, self.servo_port)
        if fd_ctrl <= 0 or fd_servo <= 0:
            print(f"连接失败: fd_ctrl={fd_ctrl}, fd_servo={fd_servo}")
            if own_node: gripper_node.destroy_node()
            return

        try:
            nrc.clear_error(fd_ctrl)
            time.sleep(0.5)
            nrc.set_servo_state(fd_ctrl, 1)
            time.sleep(1)
            nrc.set_current_mode(fd_ctrl, 2)
            nrc.set_speed(fd_ctrl, self.speed)
            nrc.set_servo_poweron(fd_ctrl)
            time.sleep(1)
            print("机械臂初始化完成")

            q_init_deg = _get_current_position(fd_ctrl, 0)
            if not q_init_deg:
                print("读取关节角失败，终止")
                return
            print(f"当前关节角(deg): {[round(v, 3) for v in q_init_deg]}")

            joint_traj_deg = self.calc_trajectory(states, np.array(q_init_deg))
            if len(joint_traj_deg) == 0:
                return

            joint_traj_deg = np.round(joint_traj_deg, 3).tolist()
            total_points   = len(joint_traj_deg)
            print(f"解算完成，共 {total_points} 个路点")

            # 夹爪轨迹插值对齐执行点数，angle(rad) → distance(m)
            gripper_hw = np.interp(
                np.linspace(0, len(gripper_traj) - 1, total_points),
                np.arange(len(gripper_traj)),
                gripper_traj
            ) / GRIPPER_ANGLE_MAX * GRIPPER_DIST_MAX

            nrc.open_servoJ(fd_servo, SERVO_VMAX, SERVO_AMAX, SERVO_JMAX)
            print(f">>> servoJ 开始执行 {total_points} 个路点 <<<")

            prev_q = np.array(_get_current_position(fd_ctrl, 0), dtype=float)
            for idx, q_target in enumerate(joint_traj_deg):
                q_target = np.array(q_target, dtype=float)
                for step in range(1, INTERP_STEPS + 1):
                    alpha    = step / INTERP_STEPS
                    q_interp = prev_q + alpha * (q_target - prev_q)
                    nrc.set_servoJ_pos(fd_servo, q_interp.tolist())
                    time.sleep(SERVO_DT)
                prev_q = q_target
                gripper_node.send(float(gripper_hw[idx]))
                rclpy.spin_once(gripper_node, timeout_sec=0)

            nrc.close_servoJ(fd_servo)
            print("执行完成")

        except Exception as e:
            print(f"执行错误: {e}")
            import traceback; traceback.print_exc()

        finally:
            print(">>> 安全断开 <<<")
            try: nrc.close_servoJ(fd_servo)
            except Exception: pass
            nrc.set_current_mode(fd_ctrl, 1)
            nrc.set_servo_poweroff(fd_ctrl)
            nrc.disconnect_robot(fd_servo)
            nrc.disconnect_robot(fd_ctrl)
            if own_node:
                gripper_node.destroy_node()


# ==================== main ====================
if __name__ == '__main__':
    rclpy.init()
    gripper_node = _GripperPublisher()
    runner = LeRobotReplayRunner()
    try:
        runner.run(
            episode_index=EPISODE_INDEX,   # None = 自动选第一个 task2
            gripper_node=gripper_node
        )
    finally:
        gripper_node.destroy_node()
        rclpy.shutdown()
