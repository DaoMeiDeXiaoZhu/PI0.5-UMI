#!/usr/bin/env python3
"""
replay_3dmouse_pickup_basket.py

回放 3D 鼠标遥操采集的 HDF5 轨迹到真实机械臂。参照 test61.py，
仅将数据源换成 3Dmousedata_pickup_basket_0708 episode 数据。

数据集: /home/user/umidata/3Dmousedata_pickup_basket_0708/episode{N}/data.hdf5
  eef_pose: (T, 14) float32，前 7 列为左臂 [x, y, z, roll, pitch, yaw, gripper]
            (单位 m / rad)，后 7 列为未使用的右臂占位 (全零)。
  language_instruction: 该 episode 对应的任务指令 (仅打印确认，不参与控制)。
"""

import os
import sys
import time
import numpy as np
import h5py
from pathlib import Path
from scipy.spatial.transform import Rotation
from scipy.interpolate import CubicSpline
from scipy.signal import savgol_filter

import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32

current_dir = os.path.dirname(os.path.abspath(__file__))

# =========================================================
# SDK 导入
# =========================================================
SDK_DIR = os.path.join(current_dir, "天链机器人-机械臂SDK(Python)/Python/Linux/x86/2403_SDK_x86")
sys.path.insert(0, SDK_DIR)
import nrc_interface as nrc

# =========================================================
# 运动学库导入
# =========================================================
from tl_kinematics import RobotKinematics

# ==================== 数据源配置 ====================
DATASET_ROOT  = Path("/home/user/umidata/3Dmousedata_pickup_basket_0708")
EPISODE       = "episode1"
DATASET_NAME  = "eef_pose"

# 夹爪换算常数：HDF5 存的是 angle(rad)，硬件接口接收 distance(m)
GRIPPER_ANGLE_MAX = 1.71   # 全开对应的角度值
GRIPPER_DIST_MAX  = 0.1    # 全开对应的硬件距离(m)

# servoJ 运动约束（同 test61.py / go_home.py）
SERVO_VMAX   = [60,    60,    60,    60,    60,    60,    60   ]  # °/s
SERVO_AMAX   = [3000,  3000,  3000,  3000,  3000,  3000,  3000 ]  # °/s²
SERVO_JMAX   = [50000, 50000, 50000, 50000, 50000, 50000, 50000]  # °/s³
SERVO_DT     = 0.01   # servoJ 透传周期 10ms
INTERP_STEPS = 7      # 相邻路点间线性插值步数（7×10ms = 70ms/点）


class _GripperPublisher(Node):
    """轻量 ROS 节点，只做 /hardware/gripper_cmd 发布。"""
    def __init__(self):
        super().__init__('hdf5_runner_gripper')
        self.pub = self.create_publisher(Float32, '/hardware/gripper_cmd', 10)

    def send(self, distance_m: float):
        msg = Float32()
        msg.data = float(distance_m)
        self.pub.publish(msg)


def _get_current_position(fd: int, coord: int) -> list:
    """x86 SWIG SDK 的 get_current_position 需要传入缓冲区，统一封装成返回列表。"""
    pos_buf = nrc.VectorDouble(7)
    ret = nrc.get_current_position(fd, coord, pos_buf)
    if ret == 0:
        return [pos_buf[i] for i in range(7)]
    return []


class HDF5TrajectoryRunner:

    def __init__(self):

        # =====================================================
        # 机械臂配置
        # =====================================================
        self.robot_ip   = "192.0.2.13"
        self.ctrl_port  = "6001"
        self.servo_port = "7000"
        self.speed      = 30   # nrc set_speed 百分比

        # =====================================================
        # URDF 与运动学
        # =====================================================
        self.urdf_path = os.path.abspath(
            os.path.join(
                current_dir,
                '../models/TCB710_06N_urdf/urdf/TCB710_06N_urdf.urdf'
            )
        )

        self.robot = RobotKinematics(
            self.urdf_path,
            "tl_robot_link0",
            "tl_robot_link_end",
            publish_ik_values=False
        )

        # 关节限位（度）[lower, upper]，对应关节 1-7（来自 joint_cfg.yaml）
        self.JOINT_LIMITS = np.array([
            [-180.,  180.],  # J1
            [-90.,  110.],  # J2
            [-180.,  180.],  # J3
            [-130.,   130.],  # J4
            [-180.,  180.],  # J5
            [-120.,   120.],  # J6
            [-180.,  180.],  # J7
        ])
        # 相邻帧最大允许关节跳变（度），超过则视为解不连续
        self.MAX_DELTA_DEG = 40.0

    def _ik_valid(self, q: np.ndarray, q_prev: np.ndarray) -> bool:
        """关节限位 + 连续性双重校验"""
        in_limits = (np.all(q >= self.JOINT_LIMITS[:, 0]) and
                     np.all(q <= self.JOINT_LIMITS[:, 1]))
        continuous = np.all(np.abs(q - q_prev) <= self.MAX_DELTA_DEG)
        return in_limits and continuous

    # =========================================================
    # RPY -> 齐次矩阵（ZYX 内旋，单位 m / rad）
    # =========================================================
    @staticmethod
    def rpy_to_matrix(x, y, z, roll, pitch, yaw):
        R = Rotation.from_euler('ZYX', [yaw, pitch, roll], degrees=False).as_matrix()
        T = np.eye(4)
        T[:3, :3] = R
        T[:3, 3] = [x, y, z]
        return T

    # =========================================================
    # HDF5 -> IK
    # q_init_deg: 从机械臂实时读取的当前关节角（度），保证在 URDF 限位内
    # =========================================================
    def calc_trajectory_from_hdf5(self, h5_filepath, dataset_name, q_init_deg, ik_step=3, exec_step=4, use_spline=True):

        print(f"正在加载 HDF5 数据: {h5_filepath}")

        with h5py.File(h5_filepath, 'r') as f:
            ef_pose_data = np.array(f[dataset_name])

        # 数据集可能存了双臂占位 (14 列)，只取前 7 列 (左臂 xyz+rpy+gripper)
        left_arm_poses = ef_pose_data[:, 0:6]   # [x, y, z, roll, pitch, yaw]  单位: m, rad
        left_gripper   = ef_pose_data[:, 6]

        total_points = len(left_arm_poses)

        q_init_deg = np.array(q_init_deg)
        T_robot_start = self.robot.fkine(q_init_deg, unit='degrees')

        # 采集器起始位姿（预计算逆矩阵，循环内复用）
        T_hdf5_start     = self.rpy_to_matrix(*left_arm_poses[0])
        T_hdf5_start_inv = np.linalg.inv(T_hdf5_start)

        print(f"机械臂起始末端位置(m): {np.round(T_robot_start[:3, 3], 4)}")

        # 1. 提取需要进行 IK 解算的稀疏索引 (确保包含首尾点)
        sparse_indices = list(range(0, total_points, ik_step))
        if sparse_indices[-1] != total_points - 1:
            sparse_indices.append(total_points - 1)

        print(f"原始轨迹共 {total_points} 个路点，降采样步长={ik_step}，仅需解算 {len(sparse_indices)} 次 IK...")

        q_sparse_deg = []
        sparse_indices_solved = []   # 记录实际解算成功的稀疏索引
        q_current_deg = q_init_deg.copy()   # ik 种子 + _ik_valid 连续性校验（度）

        start_time = time.time()

        # 2. 仅对稀疏点进行解算
        for idx in sparse_indices:

            T_hdf5_curr = self.rpy_to_matrix(*left_arm_poses[idx])

            # 增量式控制：T_target = T_robot_start @ inv(T_hdf5_start) @ T_hdf5_curr
            T_target = T_robot_start @ T_hdf5_start_inv @ T_hdf5_curr

            # ikine 接收度数种子，返回度数解（或 None）
            q_next_deg = self.robot.ikine(T_target, q_current_deg)

            # 机制①：超限或跳变则丢弃，触发 retry
            if q_next_deg is not None and not self._ik_valid(q_next_deg, q_current_deg):
                q_next_deg = None

            if q_next_deg is None:
                # 机制②：在 q_current 附近随机扰动，找满足限位+连续性的解
                rng = np.random.default_rng()
                for _ in range(200):
                    noise = rng.uniform(-10, 10, len(q_current_deg))

                    q_try_deg = self.robot.ikine(T_target, q_current_deg + noise)

                    if q_try_deg is not None and self._ik_valid(q_try_deg, q_current_deg):
                        q_next_deg = q_try_deg
                        break
                if q_next_deg is None:
                    print(f"[WARN] 原始索引 {idx} 处 IK 彻底失败（含约束），跳过此点")
                    continue   # 跳过，不终止整个解算

            q_sparse_deg.append(q_next_deg)
            sparse_indices_solved.append(idx)
            q_current_deg = q_next_deg   # 更新度数，供 _ik_valid 校验 + 下一帧 ik 种子

        print(f"稀疏 IK 解算完成，耗时: {time.time() - start_time:.2f} 秒")

        n_skipped = len(sparse_indices) - len(q_sparse_deg)
        if n_skipped:
            print(f"[WARN] 共跳过 {n_skipped} 个稀疏点，插值将绕过这些位置")

        if len(q_sparse_deg) < 2:
            print("[ERROR] 成功解算的稀疏点不足 2 个，无法插值")
            return np.array([]), left_gripper

        # use_spline=None 时自动判断：有稀疏采样或有跳过点才需要插值
        need_spline = (ik_step > 1 or n_skipped > 0) if use_spline is None else use_spline

        if need_spline:
            exec_indices = np.arange(0, total_points, exec_step)
            if exec_indices[-1] != total_points - 1:
                exec_indices = np.append(exec_indices, total_points - 1)
            print(f"正在进行关节空间三次样条插值，输出 {len(exec_indices)} 个执行点...")
            cs = CubicSpline(sparse_indices_solved, q_sparse_deg, axis=0)
            q_trajectory_deg_dense = cs(exec_indices)
            # ================= 关节空间 SG 平滑滤波 =================
            window_length = min(31, len(q_trajectory_deg_dense) - 1)
            if window_length % 2 == 0:
                window_length -= 1

            if window_length > 3:
                print(f"正在应用 Savitzky-Golay 滤波，窗口大小={window_length}...")
                q_trajectory_deg_dense = savgol_filter(
                    q_trajectory_deg_dense,
                    window_length=window_length,
                    polyorder=3,
                    axis=0
                )

        else:
            print(f"跳过样条插值，直接使用 {len(q_sparse_deg)} 个 IK 解")
            q_trajectory_deg_dense = np.array(q_sparse_deg)

        return q_trajectory_deg_dense, left_gripper

    # =========================================================
    # 核心：运行到真实机械臂
    # =========================================================
    def run_on_real_robot(self, h5_filepath, dataset_name="eef_pose", gripper_node=None):

        own_gripper_node = gripper_node is None
        if own_gripper_node:
            gripper_node = _GripperPublisher()

        fd_ctrl  = nrc.connect_robot(self.robot_ip, self.ctrl_port)
        fd_servo = nrc.connect_robot(self.robot_ip, self.servo_port)

        if fd_ctrl <= 0 or fd_servo <= 0:
            print(f"连接失败: fd_ctrl={fd_ctrl}, fd_servo={fd_servo}")
            if own_gripper_node:
                gripper_node.destroy_node()
            return

        try:
            # =========================================================
            # 第一步：初始化机械臂，读取真实关节角
            # =========================================================
            nrc.clear_error(fd_ctrl)
            time.sleep(0.5)
            nrc.set_servo_state(fd_ctrl, 1)   # 就绪
            time.sleep(1)
            nrc.set_current_mode(fd_ctrl, 2)  # 运行模式
            nrc.set_speed(fd_ctrl, self.speed)
            nrc.set_servo_poweron(fd_ctrl)
            time.sleep(1)
            print("机械臂初始化完成")

            # 读取当前关节角（度），保证在 URDF 限位内
            q_init_deg = _get_current_position(fd_ctrl, 0)
            if not q_init_deg:
                print("读取关节角失败，终止")
                return
            print(f"当前关节角(deg): {[round(v, 3) for v in q_init_deg]}")

            # =========================================================
            # 第二步：离线解算 IK 轨迹
            # =========================================================
            joint_traj_deg, gripper_traj = self.calc_trajectory_from_hdf5(
                h5_filepath, dataset_name, q_init_deg
            )

            if len(joint_traj_deg) == 0:
                return

            # calc_trajectory_from_hdf5 已将关节解转为度数，保留3位小数
            joint_traj_deg = np.round(joint_traj_deg, 3).tolist()
            total_points   = len(joint_traj_deg)
            print(f"解算完成！共 {total_points} 个点位。")

            # 夹爪轨迹插值对齐到机械臂执行点数，并换算为硬件距离(m)
            # HDF5 列 6 = gripper.angle(rad)，全开 1.71 rad → 0.1 m
            gripper_hw = np.interp(
                np.linspace(0, len(gripper_traj) - 1, total_points),
                np.arange(len(gripper_traj)),
                gripper_traj
            ) / GRIPPER_ANGLE_MAX * GRIPPER_DIST_MAX

            # =========================================================
            # 第三步：servoJ 逐点透传，每点线性插值 INTERP_STEPS 步
            # 夹爪随臂同步发布（每个路点发一次）
            # =========================================================
            nrc.open_servoJ(fd_servo, SERVO_VMAX, SERVO_AMAX, SERVO_JMAX)
            print(f">>> servoJ 已打开，开始执行 {total_points} 个路点 <<<")

            prev_q = np.array(_get_current_position(fd_ctrl, 0), dtype=float)

            for idx, q_target in enumerate(joint_traj_deg):
                q_target = np.array(q_target, dtype=float)
                for step in range(1, INTERP_STEPS + 1):
                    alpha   = step / INTERP_STEPS
                    q_interp = prev_q + alpha * (q_target - prev_q)
                    nrc.set_servoJ_pos(fd_servo, q_interp.tolist())
                    time.sleep(SERVO_DT)
                prev_q = q_target

                # 每个路点发一次夹爪指令，与机械臂同步推进
                gripper_node.send(float(gripper_hw[idx]))
                rclpy.spin_once(gripper_node, timeout_sec=0)

            nrc.close_servoJ(fd_servo)
            print("执行完成")

        except Exception as e:
            print(f"机械臂执行过程中发生错误: {e}")

        finally:
            print(">>> 安全断开 <<<")
            try:
                nrc.close_servoJ(fd_servo)
            except Exception:
                pass
            nrc.set_current_mode(fd_ctrl, 1)
            nrc.set_servo_poweroff(fd_ctrl)
            nrc.disconnect_robot(fd_servo)
            nrc.disconnect_robot(fd_ctrl)
            if own_gripper_node:
                gripper_node.destroy_node()


# =============================================================
# main
# =============================================================
if __name__ == '__main__':

    hdf5_file = DATASET_ROOT / EPISODE / "data.hdf5"

    # 执行前打印该 episode 的任务指令，便于确认数据源正确
    with h5py.File(hdf5_file, 'r') as f:
        instr = f['language_instruction'][()]
        if isinstance(instr, bytes):
            instr = instr.decode('utf-8')
        print(f"回放文件: {hdf5_file}")
        print(f"任务指令: {instr}")

    rclpy.init()

    # 先建 ROS Node（同 tianchain_arm_control_node.py 的顺序），
    # 再做 KDL/URDF 解析和 SDK 连接，避免 DDS 线程尚未建立时调用底层 C++ 库导致 abort。
    gripper_node = _GripperPublisher()

    runner = HDF5TrajectoryRunner()

    try:
        runner.run_on_real_robot(
            str(hdf5_file),
            dataset_name=DATASET_NAME,
            gripper_node=gripper_node
        )
    finally:
        gripper_node.destroy_node()
        rclpy.shutdown()
