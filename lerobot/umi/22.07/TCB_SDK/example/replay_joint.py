#!/usr/bin/env python3
"""仿照 test61.py，但直接读取 HDF5 中的 joint 数据集进行关节角回放，跳过 IK 解算。"""
import os
import sys
import time
import numpy as np
import h5py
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

# 夹爪换算常数：HDF5 存的是 angle(rad)，硬件接口接收 distance(m)
GRIPPER_ANGLE_MAX = 1.71   # 全开对应的角度值
GRIPPER_DIST_MAX  = 0.1    # 全开对应的硬件距离(m)

# servoJ 运动约束（同 test61.py）
SERVO_VMAX   = [60,    60,    60,    60,    60,    60,    60   ]  # °/s
SERVO_AMAX   = [3000,  3000,  3000,  3000,  3000,  3000,  3000 ]  # °/s²
SERVO_JMAX   = [50000, 50000, 50000, 50000, 50000, 50000, 50000]  # °/s³
SERVO_DT     = 0.01   # servoJ 透传周期 10ms
INTERP_STEPS = 7      # 相邻路点间线性插值步数（7×10ms = 70ms/点）


class _GripperPublisher(Node):
    """轻量 ROS 节点，只做 /hardware/gripper_cmd 发布。"""
    def __init__(self):
        super().__init__('hdf5_joint_runner_gripper')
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


class HDF5JointTrajectoryRunner:

    def __init__(self):

        # =====================================================
        # 机械臂配置
        # =====================================================
        self.robot_ip   = "198.51.100.15"
        self.ctrl_port  = "6001"
        self.servo_port = "7000"
        self.speed      = 30   # nrc set_speed 百分比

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

    def _clip_to_limits(self, q_deg: np.ndarray) -> np.ndarray:
        return np.clip(q_deg, self.JOINT_LIMITS[:, 0], self.JOINT_LIMITS[:, 1])

    # =========================================================
    # HDF5 joint 数据集 -> 关节轨迹（直接读取，无需 IK）
    # HDF5 "joint" 列: [j1..j7](rad), gripper.angle(rad)
    # q_init_deg: 从机械臂实时读取的当前关节角（度），作为增量控制基准
    # =========================================================
    def calc_trajectory_from_hdf5(self, h5_filepath, dataset_name, q_init_deg, exec_step=4, smooth=True):

        print(f"正在加载 HDF5 数据: {h5_filepath}")

        with h5py.File(h5_filepath, 'r') as f:
            joint_data = np.array(f[dataset_name])

        joint_rad    = joint_data[:, 0:7]
        gripper_traj = joint_data[:, 7]

        total_points = len(joint_rad)
        joint_deg    = np.degrees(joint_rad)

        # 增量式控制：以机械臂当前关节角为基准，叠加 HDF5 中相对第一帧的关节变化量
        q_init_deg = np.array(q_init_deg)
        delta_deg  = joint_deg - joint_deg[0]
        q_trajectory_deg = q_init_deg + delta_deg

        print(f"机械臂起始关节角(deg): {np.round(q_init_deg, 3)}")

        # 降采样，减少 servoJ 透传点数
        exec_indices = np.arange(0, total_points, exec_step)
        if exec_indices[-1] != total_points - 1:
            exec_indices = np.append(exec_indices, total_points - 1)

        q_trajectory_deg = q_trajectory_deg[exec_indices]
        gripper_traj     = gripper_traj[exec_indices]
        print(f"原始轨迹共 {total_points} 个路点，降采样步长={exec_step}，输出 {len(exec_indices)} 个执行点")

        if smooth:
            window_length = min(31, len(q_trajectory_deg) - 1)
            if window_length % 2 == 0:
                window_length -= 1
            if window_length > 3:
                print(f"正在应用 Savitzky-Golay 滤波，窗口大小={window_length}...")
                q_trajectory_deg = savgol_filter(
                    q_trajectory_deg,
                    window_length=window_length,
                    polyorder=3,
                    axis=0
                )

        # 关节限位裁剪（安全保护，避免叠加偏移后越限）
        out_of_range = (q_trajectory_deg < self.JOINT_LIMITS[:, 0]) | (q_trajectory_deg > self.JOINT_LIMITS[:, 1])
        if np.any(out_of_range):
            n_bad = int(np.any(out_of_range, axis=1).sum())
            print(f"[WARN] {n_bad} 个路点超出关节限位，将被裁剪")
            q_trajectory_deg = self._clip_to_limits(q_trajectory_deg)

        return q_trajectory_deg, gripper_traj

    # =========================================================
    # 核心：运行到真实机械臂
    # =========================================================
    def run_on_real_robot(self, h5_filepath, dataset_name="joint", gripper_node=None):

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

            # 读取当前关节角（度），作为增量控制基准
            q_init_deg = _get_current_position(fd_ctrl, 0)
            if not q_init_deg:
                print("读取关节角失败，终止")
                return
            print(f"当前关节角(deg): {[round(v, 3) for v in q_init_deg]}")

            # =========================================================
            # 第二步：直接从 HDF5 joint 数据集构造关节轨迹
            # =========================================================
            joint_traj_deg, gripper_traj = self.calc_trajectory_from_hdf5(
                h5_filepath, dataset_name, q_init_deg
            )

            if len(joint_traj_deg) == 0:
                return

            joint_traj_deg = np.round(joint_traj_deg, 3).tolist()
            total_points   = len(joint_traj_deg)
            print(f"轨迹构造完成！共 {total_points} 个点位。")

            # 夹爪轨迹换算为硬件距离(m)
            # HDF5 列 7 = gripper.angle(rad)，全开 1.71 rad → 0.1 m
            gripper_hw = np.array(gripper_traj) / GRIPPER_ANGLE_MAX * GRIPPER_DIST_MAX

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
                    alpha    = step / INTERP_STEPS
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

    rclpy.init()

    # 先建 ROS Node（同 test61.py 的顺序），再连接 SDK，
    # 避免 DDS 线程尚未建立时调用底层 C++ 库导致 abort。
    gripper_node = _GripperPublisher()

    runner = HDF5JointTrajectoryRunner()

    hdf5_file = "/home/user/umidata/3Dmousedata_pickup_basket_0708/episode5/data.hdf5"

    try:
        runner.run_on_real_robot(
            hdf5_file,
            dataset_name="joint",
            gripper_node=gripper_node
        )
    finally:
        gripper_node.destroy_node()
        rclpy.shutdown()
