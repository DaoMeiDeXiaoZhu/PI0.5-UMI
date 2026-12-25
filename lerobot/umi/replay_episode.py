#!/usr/bin/env python3
"""
replay_episode.py  —  用 HDF5 录制数据替代模型发布轨迹

排查思路：直接把真实采集的增量 action 喂给 arm_control_node，
如果机械臂能正确复现录制动作，说明控制链路 OK；如果还是偏，说明
是 action 格式 / 坐标系 / IK 的问题，与模型无关。

运行（在 ROS 2 环境中）:
    source /opt/ros/humble/setup.bash
    python3 replay_episode.py --episode /home/user/lerobot/umi/pika_pickup/<ep>/data.hdf5
    python3 replay_episode.py --episode /path/to/data.hdf5 --chunk 8 --start 50
"""

import argparse
import os
import sys
import time

import h5py
import numpy as np
import rclpy
from rclpy.node import Node
from scipy.spatial.transform import Rotation as R
from std_msgs.msg import Bool, Float64MultiArray

# ── 与 arm_control_node.py 保持一致 ──────────────────────────────────
CHUNK_SIZE   = 8
DIM          = 8
ACTION_TOPIC = '/arm_trajectory'
DONE_TOPIC   = '/chunk_done'


# ── action 计算（与 hdf5_to_parquet_v2.py 完全一致）─────────────────
def get_transform_matrix(eef_pos):
    T = np.eye(4)
    T[:3, :3] = R.from_euler('xyz', eef_pos[3:6]).as_matrix()
    T[:3, 3]  = eef_pos[0:3]
    return T


def compute_actions(eef_poses: np.ndarray) -> np.ndarray:
    """将 eef_pose 序列转为 [N-1, 8] 增量 action，格式与训练数据一致"""
    actions = []
    for i in range(len(eef_poses) - 1):
        T_cur   = get_transform_matrix(eef_poses[i])
        T_nxt   = get_transform_matrix(eef_poses[i + 1])
        T_delta = np.linalg.inv(T_cur) @ T_nxt

        pos  = T_delta[:3, 3]
        quat = R.from_matrix(T_delta[:3, :3]).as_quat()   # [qx, qy, qz, qw]
        if quat[3] < 0:
            quat = -quat

        gripper = eef_poses[i + 1][6]
        actions.append(np.concatenate([pos, quat, [gripper]]).astype(np.float64))
    return np.array(actions)


# ── ROS 节点 ──────────────────────────────────────────────────────────
class ReplayNode(Node):
    def __init__(self, actions: np.ndarray, chunk_size: int, start_idx: int):
        super().__init__('replay_episode_node')

        self.actions    = actions
        self.chunk_size = chunk_size
        self.cursor     = start_idx
        self.finished   = False

        self.action_pub = self.create_publisher(Float64MultiArray, ACTION_TOPIC, 10)
        self.create_subscription(Bool, DONE_TOPIC, self._done_cb, 10)

        self.get_logger().info(
            f"回放节点就绪  总帧数={len(actions)}  起始帧={start_idx}  chunk={chunk_size}"
        )

        # 等话题连接稳定后发第一个 chunk
        self._first_sent = False
        self.create_timer(1.0, self._first_send)

    def _first_send(self):
        if not self._first_sent:
            self._first_sent = True
            self._send_next_chunk()

    def _done_cb(self, msg: Bool):
        if msg.data and not self.finished:
            self.get_logger().info("✅ Done  → 下一个 chunk")
            self._send_next_chunk()

    def _send_next_chunk(self):
        if self.cursor >= len(self.actions):
            self.get_logger().info("🏁 全部帧已发完，回放结束")
            self.finished = True
            return

        end   = min(self.cursor + self.chunk_size, len(self.actions))
        chunk = self.actions[self.cursor:end].copy()

        # 不足 chunk_size 时，用零增量 + 最后一帧夹爪填充
        if len(chunk) < self.chunk_size:
            pad_row        = np.zeros(DIM)
            pad_row[3:7]   = [0.0, 0.0, 0.0, 1.0]   # 单位四元数（无旋转）
            pad_row[7]     = chunk[-1, 7]             # 保持最后一帧夹爪值
            pad = np.tile(pad_row, (self.chunk_size - len(chunk), 1))
            chunk = np.vstack([chunk, pad])

        out_msg = Float64MultiArray()
        out_msg.data = chunk.flatten().tolist()
        self.action_pub.publish(out_msg)

        self.get_logger().info(
            f"📤 [{self.cursor:4d} ~ {end-1:4d}]  "
            f"Δpos={chunk[0, :3].round(4).tolist()}  "
            f"gripper={chunk[0, 7]:.3f}"
        )
        self.cursor = end


# ── 入口 ──────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description='用 HDF5 episode 替代模型发布轨迹（控制链路排查用）'
    )
    parser.add_argument('--episode', type=str, required=True,
                        help='data.hdf5 文件路径')
    parser.add_argument('--chunk',   type=int, default=CHUNK_SIZE,
                        help=f'每次发送帧数（默认 {CHUNK_SIZE}，须与 arm_control_node 一致）')
    parser.add_argument('--start',   type=int, default=0,
                        help='从第几帧开始（默认 0）')
    args = parser.parse_args()

    if not os.path.exists(args.episode):
        print(f"[ERROR] 文件不存在: {args.episode}", file=sys.stderr)
        sys.exit(1)

    print(f"读取 {args.episode} ...")
    with h5py.File(args.episode, 'r') as f:
        eef_poses = f['eef_pose'][:]

    print(f"共 {len(eef_poses)} 帧，计算增量 action ...")
    actions = compute_actions(eef_poses)
    print(f"生成 {len(actions)} 个 action，从第 {args.start} 帧开始回放")

    if args.start >= len(actions):
        print(f"[ERROR] --start {args.start} 超过范围（共 {len(actions)} 个 action）")
        sys.exit(1)

    rclpy.init()
    node = ReplayNode(actions, args.chunk, args.start)
    try:
        while rclpy.ok() and not node.finished:
            rclpy.spin_once(node, timeout_sec=0.1)
        # 回放结束后稍等，让机械臂停稳
        time.sleep(0.5)
    except KeyboardInterrupt:
        print("用户中断")
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
