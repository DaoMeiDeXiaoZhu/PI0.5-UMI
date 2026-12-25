#!/usr/bin/env python3
"""
tianchain_arm_control_node_chunk.py

天链机械臂控制节点 (Chunk 模式, 配合 infer_bridge_node_chunk.py 使用)。
使用天链 SDK 的 servoJ 模式（关节实时透传，100Hz）。

与 tianchain_arm_control_node.py (RTC 流式版) 的区别:
  - /arm_trajectory 每条消息携带一整段 Chunk (POINTS_PER_MSG × 8 floats), 批量做 IK,
    再顺序 servoJ 执行, 执行完发一次 /chunk_done (令牌传递, 对应 infer_bridge_node_chunk.py
    的 robot_is_busy 门控), 而不是每 tick 单点流式执行。
  - 因此没有 RTC 版的「流式空闲判定重锚」/「运动中周期性重锚」那一套: 每个 chunk 执行完
    立即从真机回读关节角重同步 (self._resync_state_from_robot), 漂移天然每段清零。

但保留 RTC 版新增的其它能力 (与 tianchain_arm_control_node.py 一致):
  - 关节空间直接透传通道 (/arm_trajectory_joint, 跳过 IK), 供 infer_bridge_node_chunk.py
    的任务指令驱动回放接管使用 (回零点 + 逐帧关节回放)。
  - pinocchio 雅可比迭代 IK (tl_kinematics.RobotKinematics), 夹爪高度硬限位 (EEF_Z_MIN/MAX),
    以及逐点同步派发夹爪指令 (含夹取迟滞状态机)。

连接说明:
  fd_ctrl  → port 6001  (状态查询 / 伺服上下电 / 模式切换)
  fd_servo → port 7000  (servoJ 关节透传)

依赖:
  - pinocchio (pip install pin==3.7.0)
  - 天链 SDK .so 文件需在 SDK_DIR 下
  - 机器人 URDF 文件（填写 URDF_PATH）
"""

import os
import sys
import time
import threading
import queue
from collections import deque

import numpy as np
import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64MultiArray, Float32MultiArray, Float32, Bool
from scipy.spatial.transform import Rotation
from tl_kinematics import RobotKinematics

# ── SDK 路径 ─────────────────────────────────────────────────────────────────
_HERE = os.path.dirname(os.path.abspath(__file__))
SDK_DIR = os.path.join(
    _HERE,
    "天链机器人-机械臂SDK(Python)/Python/Linux/x86/2403_SDK_x86"
)
sys.path.insert(0, SDK_DIR)
import nrc_interface as nrc

def _get_current_position(fd: int, coord: int) -> list:
    """x86 SWIG SDK 的 get_current_position 需要传入缓冲区，统一封装成返回列表。"""
    pos = nrc.VectorDouble(7)
    ret = nrc.get_current_position(fd, coord, pos)
    if ret == 0:
        return list(pos)
    return []

# ── 连接配置 ──────────────────────────────────────────────────────────────────
ROBOT_IP   = "192.0.2.13"
CTRL_PORT  = "6001"   # 控制指令端口
SERVO_PORT = "7000"   # servoJ 透传端口

# ── 话题 ──────────────────────────────────────────────────────────────────────
ACTION_TOPIC  = '/arm_trajectory'
DONE_TOPIC    = '/chunk_done'
STATE_TOPIC   = '/model/observation_state'
GRIPPER_TOPIC = '/hardware/gripper_cmd'

# 关节空间直接透传 (回零点 / 直接按录制关节角回放用, 不经过 IK)。
# 消息格式: 8 floats = [q1..q7](度) + gripper(原始量程, 同模型输出)。
JOINT_ACTION_TOPIC = '/arm_trajectory_joint'
JOINT_DONE_TOPIC    = '/arm_trajectory_joint_done'   # 每个关节目标执行完发一次 True, 供调用方确认到位

# ── 动作格式 (Chunk 批量) ───────────────────────────────────────────────────────
POINTS_PER_MSG = 20  # 与 infer_bridge_node_chunk.py 的 CHUNK_STEPS 保持一致
DIM_PER_POINT  = 8

# ── IK 配置（请填写实际 URDF 路径和关节名）────────────────────────────────────
URDF_PATH  = os.path.join(_HERE, "../models/TCB710_06N_urdf/urdf/TCB710_06N_urdf.urdf")
BASE_LINK  = "tl_robot_link0"
EEF_LINK   = "tl_robot_link_end"
IK_RETRIES = 50

# 关节限位 (度)，与 arm_control_node.py 保持一致
JOINT_LIMITS = np.array([
    [-360.,  360.],
    [-135.,  135.],
    [-360.,  360.],
    [-235.,   55.],
    [-360.,  360.],
    [-200.,   35.],
    [-360.,  360.],
])
MAX_DELTA_DEG = 40.0   # 单次 chunk 内单关节最大变化量(度)

# ── 关节空间直接透传插值速度 (/arm_trajectory_joint, 回零点 + 逐帧回放共用) ──────
# 按最大角速度算插值步数, 而不是固定 1°/步: 逐帧回放帧间增量本来就很小 (~1°), 影响不大;
# 但回零点这种从任意姿态一次性跳到固定目标的大幅动作 (可能几十度), 固定 1°/10ms≈100°/s
# 会让机械臂表现得像"猛地甩过去", 改成按这个速度上限走, 才是正常、安全的移动速度。
JOINT_MOVE_MAX_DEG_PER_S = 30.0

# ── servoJ 运动约束 ────────────────────────────────────────────────────────────
SERVO_VMAX = [300,   300,   300,   300,   300,   300,   300  ]  # °/s
SERVO_AMAX = [3000,  3000,  3000,  3000,  3000,  3000,  3000 ]  # °/s²
SERVO_JMAX = [50000, 50000, 50000, 50000, 50000, 50000, 50000]  # °/s³
SERVO_DT   = 0.01   # servoJ 发送周期 (s)，10ms = 100Hz
INTERP_STEPS = 3    # 每个 waypoint 重复发送次数（3×10ms=30ms ≈ 1/30Hz，匹配 30Hz 训练数据帧率节奏）

# ── 世界坐标系 EEF 补偿 (m) ───────────────────────────────────────────────────
EEF_CORRECTION = np.array([0.000, 0.0, 0.0])  # X 方向补偿，与 arm_control_node.py 一致

# ── 夹爪高度限制 (m, BASE_LINK 坐标系下 z) ─────────────────────────────────────
# 对 IK 目标位姿的 z 做硬限位, 防止夹爪抬太高 / 扎太低。默认 ±inf = 不限制, 按需填实际值。
EEF_Z_MIN = 0.13   # 最低高度 (如台面上方安全高度, 例: 0.05)
EEF_Z_MAX = 0.60     # 最高高度 (例: 0.60)

# ── 绝对位姿 z 偏移: 按夹爪张开/夹取状态分别线性斜坡到目标偏移 (m), 在 clip 限位之前施加 ──
# 张开状态 → 斜坡到 EEF_Z_OFFSET_OPEN (负值, 整体下压)；
# 夹取状态 → 斜坡到 EEF_Z_OFFSET_CLOSE (正值, 整体抬高)。
# 夹取状态判定: target_gripper < EEF_GRIP_THRESHOLD 需连续保持 EEF_Z_OFFSET_HOLD_S 秒才确认进入
# (防抖)；不满足该条件时立即视为张开状态。状态切换后, 偏移量从切换时刻的值开始,
# 用 EEF_Z_OFFSET_RAMP_S 秒线性过渡到目标值。
EEF_Z_OFFSET_OPEN   = -0.00   # 张开状态最终偏移: 下压 5mm 15mm
EEF_Z_OFFSET_CLOSE  = 0.00    # 夹取状态最终偏移: 抬高 5mm  15mm
EEF_GRIP_THRESHOLD  = 1.3      # target_gripper 低于此值视为"正在夹取"的原始信号
EEF_Z_OFFSET_HOLD_S = 1.0      # 原始夹取信号需连续保持这么久才确认进入夹取状态
EEF_Z_OFFSET_RAMP_S = 5.0      # 状态切换后偏移量线性过渡的时长

# ── 夹爪指令延迟 (仅模型推理路径 /arm_trajectory 生效) ──────────────────────────
# 模型推理时夹爪经常比位姿"夹太早/放太早", 让夹爪指令相对机械臂位姿滞后 N 帧执行来修正。
GRIPPER_DELAY_FRAMES = 0


class TianchainArmNode(Node):

    def __init__(self):
        super().__init__('tianchain_arm_control_node_chunk')

        # ── SDK 连接句柄 ──────────────────────────────────────────────────────
        self.fd_ctrl  = -1
        self.fd_servo = -1

        # ── 机器人状态 ────────────────────────────────────────────────────────
        self.T_robot_start     = None
        self.T_robot_start_inv = None
        self.q_current_deg     = None   # 当前关节角 (度)，shape (7,)
        self.current_gripper_val = 1.71
        self.start_time          = time.time()
        self._gripping_mode      = False
        self._prev_gripper_raw   = 1.71
        self._opening_count      = 0
        self._gripper_can_reenter = True
        self._gripper_delay_buffer = deque(
            [self.current_gripper_val] * GRIPPER_DELAY_FRAMES, maxlen=GRIPPER_DELAY_FRAMES
        )

        # ── z 偏移斜坡状态机 (张开/夹取) ──────────────────────────────────────
        self._grip_raw_since_ts        = None    # target_gripper 连续 < 阈值的起始时刻
        self._eef_offset_state         = 'open'  # 'open' | 'close'
        self._eef_offset_state_start_ts = time.time()
        self._eef_offset_value_at_state_start = 0.0
        self._eef_z_offset_current     = 0.0

        # ── 运动队列 ──────────────────────────────────────────────────────────
        self.pose_queue    = queue.Queue(maxsize=5)
        self.joint_queue   = queue.Queue(maxsize=5)
        self._q_lock       = threading.Lock()

        # ── RobotKinematics (pinocchio 雅可比迭代 IK) ───────────────────────────
        self.ik_solver = RobotKinematics(
            URDF_PATH, BASE_LINK, EEF_LINK, publish_ik_values=False
        )

        # ── 初始化机器人 ──────────────────────────────────────────────────────
        self._init_robot()

        # ── ROS 订阅 / 发布 / 定时器 ──────────────────────────────────────────
        self.create_subscription(Float64MultiArray, ACTION_TOPIC, self._action_callback, 10)
        self.create_subscription(Float64MultiArray, JOINT_ACTION_TOPIC, self._joint_action_callback, 10)

        self.chunk_done_pub = self.create_publisher(Bool,              DONE_TOPIC,       10)
        self.state_pub      = self.create_publisher(Float32MultiArray, STATE_TOPIC,      10)
        self.gripper_pub    = self.create_publisher(Float32,           GRIPPER_TOPIC,    10)
        self.joint_done_pub = self.create_publisher(Bool,              JOINT_DONE_TOPIC, 10)

        self.create_timer(1.0 / 30.0, self._publish_state_timer)
        self.create_timer(1.0, self._log_eef_z_timer)

        threading.Thread(target=self._ik_worker, daemon=True).start()
        threading.Thread(target=self._joint_worker, daemon=True).start()

        self._gripper_timer   = self.create_timer(1.0, self._open_gripper_once)
        self._gripper_opened  = False

        self.get_logger().info('天链机械臂控制节点 (Chunk 模式) 已启动')

    # ─────────────────────────────────────────────────────────────────────────
    # 初始化
    # ─────────────────────────────────────────────────────────────────────────
    def _init_robot(self):
        self.fd_ctrl  = nrc.connect_robot(ROBOT_IP, CTRL_PORT)
        self.fd_servo = nrc.connect_robot(ROBOT_IP, SERVO_PORT)

        if self.fd_ctrl <= 0 or self.fd_servo <= 0:
            self.get_logger().error('SDK 连接失败！请检查 IP 和端口。')
            return

        nrc.clear_error(self.fd_ctrl)
        nrc.clear_error(self.fd_servo)
        time.sleep(0.5)
        nrc.set_servo_state(self.fd_ctrl, 1)   # 就绪
        time.sleep(1.0)
        nrc.set_current_mode(self.fd_ctrl, 2)  # 运行模式
        nrc.set_speed(self.fd_ctrl, 30)
        nrc.set_servo_poweron(self.fd_ctrl)
        time.sleep(1.0)

        q_deg = _get_current_position(self.fd_ctrl, 0)
        if q_deg and len(q_deg) >= 6:
            with self._q_lock:
                self.q_current_deg = np.array(q_deg[:7], dtype=float)
            self.T_robot_start     = self.ik_solver.fkine(self.q_current_deg, unit='degrees')
            self.T_robot_start_inv = np.linalg.inv(self.T_robot_start)
            self.get_logger().info('>>> 已锚定 t=0 初始位姿 <<<')
        else:
            self.get_logger().error('初始化失败：无法读取关节角！')
            return

        nrc.open_servoJ(self.fd_servo, SERVO_VMAX, SERVO_AMAX, SERVO_JMAX)
        self.get_logger().info('机器人初始化完成，servoJ 已打开')

    # ─────────────────────────────────────────────────────────────────────────
    # 状态发布 (30Hz)
    # ─────────────────────────────────────────────────────────────────────────
    def _publish_state_timer(self):
        if self.T_robot_start_inv is None or self.q_current_deg is None:
            return

        with self._q_lock:
            q_deg = self.q_current_deg.copy()
        T_curr = self.ik_solver.fkine(q_deg, unit='degrees')
        T_rel  = self.T_robot_start_inv @ T_curr

        state_pos  = T_rel[:3, 3]
        state_quat = Rotation.from_matrix(T_rel[:3, :3]).as_quat()
        if state_quat[3] < 0:
            state_quat = -state_quat

        state_8d = np.concatenate([state_pos, state_quat, [self.current_gripper_val]])
        msg = Float32MultiArray()
        msg.data = state_8d.astype(np.float32).tolist()
        self.state_pub.publish(msg)

    def _log_eef_z_timer(self):
        if self.q_current_deg is None:
            return
        with self._q_lock:
            q_deg = self.q_current_deg.copy()
        T_curr = self.ik_solver.fkine(q_deg, unit='degrees')
        self.get_logger().info(f'[EEF] z = {T_curr[2, 3]:.4f} m')

    # ─────────────────────────────────────────────────────────────────────────
    # 夹爪发布
    # ─────────────────────────────────────────────────────────────────────────
    def _dispatch_gripper(self, target_gripper):
        """同步派发一个夹爪指令 (与机械臂点一对一, 在 IK/关节线程内直接调用)。
        含夹取迟滞状态机 + 模型值→硬件量程映射。"""
        target_gripper = float(target_gripper)
        ctrl_gripper = target_gripper
        GRIPPER_MODEL_MAX = 1.71
        GRIPPER_HW_MAX    = 0.1

        if target_gripper > self._prev_gripper_raw:
            self._opening_count += 1
        else:
            self._opening_count = 0
        self._prev_gripper_raw = target_gripper

        if self._gripping_mode and self._opening_count >= 5:
            self._gripping_mode = False
            self._opening_count = 0

        if not self._gripping_mode:
            if target_gripper >= 1.0:
                self._gripper_can_reenter = True
            elif self._gripper_can_reenter:
                self._gripping_mode = True
                self._gripper_can_reenter = False
                self._opening_count = 0

        if self._gripping_mode:
            ctrl_gripper = target_gripper

        msg = Float32()
        msg.data = ctrl_gripper / (GRIPPER_MODEL_MAX / GRIPPER_HW_MAX)
        self.gripper_pub.publish(msg)
        self.current_gripper_val = target_gripper

    def _dispatch_gripper_delayed(self, target_gripper):
        """相对机械臂位姿滞后 GRIPPER_DELAY_FRAMES 帧派发夹爪指令 (仅模型推理路径调用)。
        缓冲区以当前夹爪值预填充, 保证延迟生效前不会提前触发夹取/放开。"""
        if GRIPPER_DELAY_FRAMES <= 0:
            self._dispatch_gripper(target_gripper)
            return
        delayed_cmd = self._gripper_delay_buffer[0]
        self._gripper_delay_buffer.append(target_gripper)
        self._dispatch_gripper(delayed_cmd)

    def _open_gripper_once(self):
        if not self._gripper_opened:
            self._gripper_opened = True
            msg = Float32()
            msg.data = 0.1
            self.gripper_pub.publish(msg)
            self.get_logger().info('>>> 夹爪已打开 (初始化) <<<')
        self._gripper_timer.cancel()

    def _publish_state_now(self):
        if self.T_robot_start_inv is None or self.q_current_deg is None:
            return
        with self._q_lock:
            q_deg = self.q_current_deg.copy()
        T_curr = self.ik_solver.fkine(q_deg, unit='degrees')
        T_rel  = self.T_robot_start_inv @ T_curr
        state_pos  = T_rel[:3, 3]
        state_quat = Rotation.from_matrix(T_rel[:3, :3]).as_quat()
        if state_quat[3] < 0:
            state_quat = -state_quat
        state_8d = np.concatenate([state_pos, state_quat, [self.current_gripper_val]])
        msg = Float32MultiArray()
        msg.data = state_8d.astype(np.float32).tolist()
        self.state_pub.publish(msg)

    def _publish_done(self):
        msg = Bool()
        msg.data = True
        self.chunk_done_pub.publish(msg)

    # ─────────────────────────────────────────────────────────────────────────
    # Action 接收
    # ─────────────────────────────────────────────────────────────────────────
    def _action_callback(self, msg: Float64MultiArray):
        expected = POINTS_PER_MSG * DIM_PER_POINT
        if len(msg.data) != expected:
            self.get_logger().warn(f'消息长度异常: {len(msg.data)} != {expected}')
            return
        actions = np.array(msg.data).reshape(POINTS_PER_MSG, DIM_PER_POINT)
        try:
            self.pose_queue.put(actions, block=False)
        except queue.Full:
            self.get_logger().warn('运动队列已满，丢弃并发送 Done。')
            self._publish_done()

    def _joint_action_callback(self, msg: Float64MultiArray):
        """关节空间直接透传: 每条消息是 [q1..q7](度) + gripper, 不经过 IK。"""
        if len(msg.data) != DIM_PER_POINT:
            self.get_logger().warn(f'关节消息长度异常: {len(msg.data)} != {DIM_PER_POINT}')
            return
        target = np.array(msg.data, dtype=float)   # [8]
        try:
            self.joint_queue.put(target, block=False)
        except queue.Full:
            try:
                self.joint_queue.get_nowait()
            except queue.Empty:
                pass
            try:
                self.joint_queue.put_nowait(target)
            except queue.Full:
                pass

    # ─────────────────────────────────────────────────────────────────────────
    # IK 批量求解
    # ─────────────────────────────────────────────────────────────────────────
    def _update_eef_z_offset(self, target_gripper: float) -> float:
        """按夹爪张开/夹取状态计算当前应施加的绝对位姿 z 偏移。
        target_gripper < EEF_GRIP_THRESHOLD 连续保持 EEF_Z_OFFSET_HOLD_S 秒才确认进入夹取状态
        (防抖)，其余情况一律视为张开状态。状态切换后, 偏移量从切换时刻的值开始, 用
        EEF_Z_OFFSET_RAMP_S 秒线性过渡到对应状态的目标值 (EEF_Z_OFFSET_OPEN / _CLOSE)。"""
        now = time.time()
        target_gripper = float(target_gripper)

        if target_gripper < EEF_GRIP_THRESHOLD:
            if self._grip_raw_since_ts is None:
                self._grip_raw_since_ts = now
            held_long_enough = (now - self._grip_raw_since_ts) >= EEF_Z_OFFSET_HOLD_S
        else:
            self._grip_raw_since_ts = None
            held_long_enough = False

        desired_state = 'close' if held_long_enough else 'open'
        if desired_state != self._eef_offset_state:
            self._eef_offset_value_at_state_start = self._eef_z_offset_current
            self._eef_offset_state = desired_state
            self._eef_offset_state_start_ts = now

        target_val = EEF_Z_OFFSET_CLOSE if self._eef_offset_state == 'close' else EEF_Z_OFFSET_OPEN
        progress = min((now - self._eef_offset_state_start_ts) / EEF_Z_OFFSET_RAMP_S, 1.0)
        self._eef_z_offset_current = (
            self._eef_offset_value_at_state_start
            + (target_val - self._eef_offset_value_at_state_start) * progress
        )
        return self._eef_z_offset_current

    def _ik_valid(self, q_deg: np.ndarray, q_prev_deg: np.ndarray) -> bool:
        in_limits  = (np.all(q_deg >= JOINT_LIMITS[:, 0]) and
                      np.all(q_deg <= JOINT_LIMITS[:, 1]))
        continuous = np.all(np.abs(q_deg - q_prev_deg) <= MAX_DELTA_DEG)
        return in_limits and continuous

    def _solve_ik_batch(self, actions: np.ndarray):
        q_cur_deg = self.q_current_deg.copy()
        rng = np.random.default_rng()

        T_base  = self.ik_solver.fkine(q_cur_deg, unit='degrees')
        # 真机回读的物理位姿里已经包含了上一个 chunk 生效的 z 偏移 (机械臂真的移动过去了),
        # 减掉还原成不含偏移的"干净"基准, 避免这个 chunk 重新叠加偏移时被重复计入
        # (否则只要夹爪状态不变, 偏移会按 chunk 节奏不断累积漂移)。
        T_base[2, 3] -= self._eef_z_offset_current
        T_accum = np.eye(4)   # 顺序累积：action[j] = body-frame delta(j→j+1)

        joint_traj   = []
        gripper_traj = []

        for i, action in enumerate(actions):
            action_pos  = action[0:3]
            action_quat = action[3:7] / np.linalg.norm(action[3:7])
            gripper_cmd = action[7]

            T_delta = np.eye(4)
            T_delta[:3, :3] = Rotation.from_quat(action_quat).as_matrix()
            T_delta[:3, 3]  = action_pos

            T_accum  = T_accum @ T_delta
            T_target = T_base @ T_accum
            # 按夹爪开合状态斜坡出的 z 偏移, 加在 clip 之前, 保证偏移后仍落在 [EEF_Z_MIN, EEF_Z_MAX] 内。
            T_target[2, 3] += self._update_eef_z_offset(gripper_cmd)
            # 限制夹爪高度: 把累积目标的 z clamp 进 [EEF_Z_MIN, EEF_Z_MAX], 防止抬太高/扎太低。
            T_target[2, 3] = np.clip(T_target[2, 3], EEF_Z_MIN, EEF_Z_MAX)
            T_ik = T_target.copy()
            T_ik[:3, 3] += EEF_CORRECTION

            q_next_deg = self.ik_solver.ikine(T_ik, q_cur_deg)

            if q_next_deg is not None and not self._ik_valid(q_next_deg, q_cur_deg):
                q_next_deg = None

            if q_next_deg is None:
                for _ in range(IK_RETRIES):
                    noise     = rng.uniform(-5, 5, len(q_cur_deg))
                    q_try_deg = self.ik_solver.ikine(T_ik, q_cur_deg + noise)
                    if q_try_deg is not None:
                        if self._ik_valid(q_try_deg, q_cur_deg):
                            q_next_deg = q_try_deg
                            break

            if q_next_deg is None:
                self.get_logger().warn(f'IK 第 {i} 点求解失败，中止 Chunk')
                self._resync_state_from_robot()
                self._publish_done()
                return None, None

            joint_traj.append(q_next_deg)
            gripper_traj.append(gripper_cmd)
            q_cur_deg = q_next_deg

        return joint_traj, gripper_traj

    # ─────────────────────────────────────────────────────────────────────────
    # IK 工作线程：求解 + servoJ 执行
    # ─────────────────────────────────────────────────────────────────────────
    def _ik_worker(self):
        while rclpy.ok():
            try:
                actions = self.pose_queue.get(timeout=1.0)
            except queue.Empty:
                continue

            joint_traj, gripper_traj = self._solve_ik_batch(actions)
            if joint_traj is None:
                continue

            try:
                # servoJ 执行：线性插值平滑过渡到 IK 目标, 每点执行完同步派发对应夹爪指令
                with self._q_lock:
                    prev_q = self.q_current_deg.copy()

                for q_target, g_cmd in zip(joint_traj, gripper_traj):
                    q_target = np.array(q_target)
                    for step in range(INTERP_STEPS):
                        alpha = (step + 1) / INTERP_STEPS
                        q_interp = prev_q + alpha * (q_target - prev_q)
                        nrc.set_servoJ_pos(self.fd_servo, q_interp.tolist())
                        time.sleep(SERVO_DT)
                    prev_q = q_target
                    with self._q_lock:
                        self.q_current_deg = q_target
                    self._dispatch_gripper_delayed(g_cmd)

                time.sleep(0.05)
                self._resync_state_from_robot()

                self._publish_state_now()
                self._publish_done()
                self.get_logger().info('Chunk 执行完成')

            except Exception as e:
                self.get_logger().error(f'执行异常: {e}')
                self._publish_state_now()
                self._publish_done()

    # ─────────────────────────────────────────────────────────────────────────
    # 关节空间工作线程: 回零点 / 直接按录制关节角回放 (跳过 IK)
    # ─────────────────────────────────────────────────────────────────────────
    def _joint_worker(self):
        while rclpy.ok():
            try:
                target = self.joint_queue.get(timeout=1.0)
            except queue.Empty:
                continue

            q_target = target[:7]
            gripper_cmd = target[7]

            in_limits = (np.all(q_target >= JOINT_LIMITS[:, 0]) and
                         np.all(q_target <= JOINT_LIMITS[:, 1]))
            if not in_limits:
                self.get_logger().warn(f'关节目标超出限位, 丢弃: {np.round(q_target, 1)}')
                continue

            try:
                with self._q_lock:
                    prev_q = self.q_current_deg.copy()

                # 按 JOINT_MOVE_MAX_DEG_PER_S 这个角速度上限算插值步数和时长, 而不是固定
                # 1°/步。回零点(可能几十度的大跳变)和逐帧关节回放(帧间增量很小)用同一套
                # 逻辑都合适: 大位移会被拉长到安全速度, 小位移本来就没几步、影响不大。
                max_delta_deg = float(np.max(np.abs(q_target - prev_q)))
                duration_s = max_delta_deg / JOINT_MOVE_MAX_DEG_PER_S
                steps = max(1, int(round(duration_s / SERVO_DT)))
                for s in range(1, steps + 1):
                    # smoothstep 缓动: 起止速度为 0, 避免恒速插值在起止瞬间的速度突变。
                    x = s / steps
                    alpha = x * x * (3 - 2 * x)
                    q_interp = prev_q + alpha * (q_target - prev_q)
                    nrc.set_servoJ_pos(self.fd_servo, q_interp.tolist())
                    time.sleep(SERVO_DT)

                with self._q_lock:
                    self.q_current_deg = q_target.copy()
                self._dispatch_gripper(gripper_cmd)
                # 关节回放期间不会调用 _update_eef_z_offset, 但回放完成后真机位姿已经是
                # "干净"的 (没有 z 偏移), 把偏移状态机归零, 避免带着回放前的过期偏移值
                # 进入下一个 chunk 的 T_base。
                self._grip_raw_since_ts = None
                self._eef_offset_state = 'open'
                self._eef_offset_state_start_ts = time.time()
                self._eef_offset_value_at_state_start = 0.0
                self._eef_z_offset_current = 0.0

            except Exception as e:
                self.get_logger().error(f'关节执行异常: {e}')

            ack = Bool()
            ack.data = True
            self.joint_done_pub.publish(ack)

    # ─────────────────────────────────────────────────────────────────────────
    # 重同步
    # ─────────────────────────────────────────────────────────────────────────
    def _resync_state_from_robot(self):
        q_deg = _get_current_position(self.fd_ctrl, 0)
        if q_deg and len(q_deg) >= 6:
            with self._q_lock:
                self.q_current_deg = np.array(q_deg[:7], dtype=float)

    # ─────────────────────────────────────────────────────────────────────────
    # 关闭
    # ─────────────────────────────────────────────────────────────────────────
    def shutdown(self):
        try:
            nrc.close_servoJ(self.fd_servo)
        except Exception:
            pass
        nrc.set_current_mode(self.fd_ctrl, 1)  # 运行模式
        nrc.disconnect_robot(self.fd_servo)
        nrc.disconnect_robot(self.fd_ctrl)


def main(args=None):
    rclpy.init(args=args)
    node = TianchainArmNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info('收到停止信号')
    finally:
        node.shutdown()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
