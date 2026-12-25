#!/usr/bin/env python3
"""
read_eef_z.py

读取当前关节角, 用 TracIK 正解出当前 EEF 位姿, 打印其在 BASE_LINK 坐标系下的 z 高度。

用法:
  1. 手动把机械臂夹爪移动到安全范围的最下面位置;
  2. 运行本脚本, 读出打印的 EEF z;
  3. 把该值填到 tianchain_arm_control_node.py 的 EEF_Z_MIN。

可选 --watch: 持续刷新打印 (Ctrl+C 退出), 方便边挪臂边看当前高度。

依赖与配置均与 tianchain_arm_control_node.py 保持一致。
"""

import os
import sys
import time
import argparse

import numpy as np
from scipy.spatial.transform import Rotation
from tracikpy import TracIKSolver

# ── SDK 路径 (与 tianchain_arm_control_node.py 一致) ──────────────────────────
_HERE = os.path.dirname(os.path.abspath(__file__))
SDK_DIR = os.path.join(
    _HERE,
    "天链机器人-机械臂SDK(Python)/Python/Linux/x86/2403_SDK_x86"
)
sys.path.insert(0, SDK_DIR)
import nrc_interface as nrc

# ── 连接 / IK 配置 (与 tianchain_arm_control_node.py 一致) ────────────────────
ROBOT_IP  = "198.51.100.15"
CTRL_PORT = "6001"

URDF_PATH = os.path.join(_HERE, "../models/TCB710_06N_urdf/urdf/TCB710_06N_urdf.urdf")
BASE_LINK = "tl_robot_link0"
EEF_LINK  = "tl_robot_link_end"


def _get_current_position(fd: int, coord: int) -> list:
    """x86 SWIG SDK 的 get_current_position 需要传入缓冲区, 封装成返回列表。"""
    pos = nrc.VectorDouble(7)
    ret = nrc.get_current_position(fd, coord, pos)
    if ret == 0:
        return list(pos)
    return []


def read_eef_pose(fd_ctrl, ik_solver):
    """读当前关节角并正解, 返回 (q_deg[7], T_4x4) 或 (None, None)。"""
    q_deg = _get_current_position(fd_ctrl, 0)
    if not q_deg or len(q_deg) < 6:
        return None, None
    q_deg = np.array(q_deg[:7], dtype=float)
    T = ik_solver.fk(np.radians(q_deg))
    return q_deg, T


def print_pose(q_deg, T):
    pos = T[:3, 3]
    quat = Rotation.from_matrix(T[:3, :3]).as_quat()  # x y z w
    print(f"关节角(度): {np.array2string(q_deg, precision=2, suppress_small=True)}")
    print(f"EEF 位置(m): x={pos[0]:.4f}  y={pos[1]:.4f}  z={pos[2]:.4f}")
    print(f"EEF 四元数 (xyzw): {np.array2string(quat, precision=4, suppress_small=True)}")
    print(f">>> 当前 EEF_Z = {pos[2]:.4f} m  (可作为 EEF_Z_MIN) <<<")


def main():
    parser = argparse.ArgumentParser(description="读取当前 EEF z 高度")
    parser.add_argument("--watch", action="store_true", help="持续刷新打印, Ctrl+C 退出")
    parser.add_argument("--hz", type=float, default=5.0, help="--watch 刷新频率 (Hz)")
    args = parser.parse_args()

    ik_solver = TracIKSolver(URDF_PATH, BASE_LINK, EEF_LINK, solve_type="Distance")

    fd_ctrl = nrc.connect_robot(ROBOT_IP, CTRL_PORT)
    if fd_ctrl <= 0:
        print(f"SDK 连接失败! 检查 IP({ROBOT_IP}) / 端口({CTRL_PORT})。")
        sys.exit(1)

    try:
        if args.watch:
            period = 1.0 / max(args.hz, 0.1)
            print("持续读取中 (Ctrl+C 退出)...\n")
            while True:
                q_deg, T = read_eef_pose(fd_ctrl, ik_solver)
                if q_deg is None:
                    print("读取关节角失败, 重试中...")
                else:
                    print_pose(q_deg, T)
                    print("-" * 50)
                time.sleep(period)
        else:
            q_deg, T = read_eef_pose(fd_ctrl, ik_solver)
            if q_deg is None:
                print("读取关节角失败! 无法获取当前位姿。")
                sys.exit(1)
            print_pose(q_deg, T)
    except KeyboardInterrupt:
        print("\n已退出。")
    finally:
        nrc.disconnect_robot(fd_ctrl)


if __name__ == "__main__":
    main()
