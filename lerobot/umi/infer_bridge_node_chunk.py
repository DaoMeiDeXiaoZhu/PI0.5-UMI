#!/usr/bin/env python3
"""
infer_bridge_node_chunk.py  (运行于系统 Python 3.10 + ROS 2 Humble)

职责 (Chunk 模式推理版, 保留 RTC 版新增的任务指令切换 + 回放接管功能):
1. 处理所有 rclpy I/O: 订阅相机 + 8D 状态 + /chunk_done; 发布 /arm_trajectory。
2. 令牌传递: 收到 /chunk_done 才解锁下一次推理 (与旧 chunk 版一致)。
3. 图像 resize 到 224x224, 通过本地 ZMQ 把观测发给 policy_server_chunk.py 跑推理,
   拿回整段 action_chunk 后取前 CHUNK_STEPS 步一次性以 flat 数组发出 (N×8 → 240 floats)。
4. 任务指令驱动的回放接管: 跟 pickup_instruction.py 共享 task_instruction.json (视觉分析脚本
   按固定环形状态机 取物 -> 放篮子 -> 摇铃 -> 取物 ... 写入)。指令为"取物"时维持模型(chunk)
   控制; 指令变成"放篮子"或"摇铃"时自动切到回放模式: (a) 先发一个"回零点"关节目标,
   (b) 再把 hdf5 里录制的关节角序列 (joint 数据集, 已经是关节空间, 不用 IK) 逐帧发布到
   /arm_trajectory_joint, 交给 tianchain_arm_control_node.py 的关节空间直接透传线程执行
   (跳过 IK, 也不新开 SDK 连接、不跟已占用端口的机械臂控制节点抢连接)。
   轨迹播完后停在原地等待, 期间指令再怎么在"放篮子"/"摇铃"之间变化都不会重新触发回放;
   只有指令变回"取物"才恢复模型控制。
   为避免打断正在执行中的动作 chunk, 只有机械臂处于空闲 (robot_is_busy=False) 时才会
   检测/切换到回放模式; 回放期间及回放完成后的 PAUSED 状态都不会触发新的模型推理。
   hdf5 关节数据在节点启动时就在后台线程读好 (纯数组读取+弧度转角度, 不连 SDK), 指令一
   变就能立即开始播放, 不用现算。
   当前控制模式每 10s 打印一次日志, 便于确认状态机没卡住。

这样 rclpy(3.10) 与 lerobot(3.12) 分处两个进程, 互不污染。

依赖: 在 ROS 环境里 `pip install pyzmq` (cv2 由 cv_bridge 提供; h5py 读回放数据)。
"""

import os
import json
import time
import queue
import pickle
import threading

import cv2
import h5py
import numpy as np
import zmq
import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32MultiArray, Float64MultiArray, Bool
from sensor_msgs.msg import Image
from cv_bridge import CvBridge

# 必须与数据转换脚本 (TARGET_W, TARGET_H) 完全一致
TARGET_W, TARGET_H = 224, 224

# 本地通信地址 (与 policy_server_chunk 一致)
ZMQ_ADDR = "tcp://127.0.0.1:5555"
# 推理回复超时 (ms): chunk 模式 server 端要跑一次完整推理, 比 RTC 单步慢很多。
ZMQ_RECV_TIMEOUT_MS = 15000

# 与 pickup_instruction.py 共享的指令文件 (同目录下); 该文件由视觉分析脚本按
# 固定环形状态机 (取物 -> 放篮子 -> 摇铃 -> 取物 ...) 写入，本节点只读取。
INSTRUCTION_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "task_instruction.json")

# 默认/兜底指令: 指令文件不存在或读取失败时使用
TASK_INSTRUCTION = "Take the item from the table and place it in the basket"

# pickup_instruction.py 环形状态机的三个指令 (逐字一致)。取物时维持模型控制; 放篮子/摇铃
# 时切到回放模式; 其余(未识别的)指令不触发任何切换, 保持当前模式不变。
INSTRUCTION_TAKE_ITEM    = "Take the item from the table and place it in the basket"
INSTRUCTION_PLACE_BASKET = "Place the basket on the table onto the shelf at the corner of the table"
INSTRUCTION_RING_BELL    = "Ringing the bell"
REPLAY_TRIGGER_INSTRUCTIONS = {INSTRUCTION_PLACE_BASKET, INSTRUCTION_RING_BELL}
MODE_CONTROL_INSTRUCTIONS = {INSTRUCTION_TAKE_ITEM}
# 控制模式心跳日志间隔 (s)
MODE_LOG_INTERVAL_S = 10.0

# 摄像头话题 -> 模型输入特征键名 (须与训练数据特征名逐字一致)
CAMERA_MAPPING = {
    '/camera_fisheye/color/image_raw': 'observation.images.pika_fish_l',
    '/camera/color/image_raw':         'observation.images.pika_depth_l',
}

# 每次推理取前 N 步打包发出
CHUNK_STEPS = 20

# ── 任务指令驱动的回放接管 ───────────────────────────────────────────────────────
# 与 test61.py 里 main() 硬编码的 hdf5_file 保持一致; 这里直接读它的 joint 数据集(关节空间,
# 弧度), 不再走 eef_pose -> IK 那条路, 也不导入/不运行 test61.py。
REPLAY_HDF5_1 = "/home/user/episode13/data.hdf5"   #拍铃铛 + 抓篮子                                     # 同 test61.py
REPLAY_JOINT_DATASET = "joint"     # (T, 8) = [q1..q7](rad) + gripper(原始量程)
REPLAY_EXEC_STEP = 1               # 降采样步长, 1=不降采样(逐帧回放)
# 回放发布节拍 (s/点): 与 tianchain_arm_control_node.py 单点 servoJ 执行时间量级对齐,
# 帧间关节位移很小时 (~1°) 单点执行仅需几个 10ms, 这个节拍留了余量。
REPLAY_PERIOD_S = 0.05

# 回零点关节目标 (度), 同 go_home.py 的 TARGET。回放前先回到这个位姿, 保证跟 hdf5 录制的
# 起始位姿一致 (hdf5 第 0 帧本身也接近这个姿态), 避免从任意位置直接跳到轨迹第一帧。
HOME_TARGET_DEG = [0.0, 0.0, 0.0, -35.0, 0.0, 0.0, 0.0]
# 与 tianchain_arm_control_node.py 的关节空间直接透传通道一致 (跳过 IK)。
JOINT_ACTION_TOPIC = '/arm_trajectory_joint'
JOINT_DONE_TOPIC    = '/arm_trajectory_joint_done'
# 回零点是一次性大幅动作 (可能几十度), 等它执行完的 ack 超时时间; 平时逐帧回放不用等 ack。
HOME_ACK_TIMEOUT_S = 15.0


# ── 版本无关的 numpy 编解码 ──
def _enc(a):
    a = np.ascontiguousarray(a)
    return {"b": a.tobytes(), "d": str(a.dtype), "s": tuple(a.shape)}


def _dec(t):
    return np.frombuffer(t["b"], dtype=np.dtype(t["d"])).reshape(t["s"]).copy()


def _load_replay_joint_targets(h5_path, dataset_name=REPLAY_JOINT_DATASET, exec_step=REPLAY_EXEC_STEP):
    """直接读 hdf5 里录制的关节角序列 (弧度) -> 关节空间回放目标 [q1..q7](度) + gripper。

    不涉及末端位姿、不用 IK: hdf5 的 joint 数据集本身就是关节空间轨迹, 跟 tianchain_arm_
    control_node.py 关节空间直接透传通道格式一致, 拿来就能发布。
    """
    with h5py.File(h5_path, 'r') as f:
        joint_data = np.array(f[dataset_name])   # (T, 8): 前7列关节角(rad), 第8列夹爪(原始量程)

    total_points = len(joint_data)
    indices = list(range(0, total_points, exec_step))
    if indices[-1] != total_points - 1:
        indices.append(total_points - 1)

    targets = []
    for idx in indices:
        q_deg = np.degrees(joint_data[idx, :7])
        gripper = joint_data[idx, 7]
        targets.append(np.concatenate([q_deg, [gripper]]).astype(np.float64))

    return targets


class InferBridgeNode(Node):
    def __init__(self):
        super().__init__('infer_bridge_node_chunk')
        self.bridge = CvBridge()

        # 令牌: False=空闲可推理, True=机械臂执行中
        self.robot_is_busy = False

        # 数据缓存
        self.latest_state_8d = None
        self.latest_images = {key: None for key in CAMERA_MAPPING.values()}

        # 送往推理工作线程的观测队列 (容量 1, 只保最新)
        self._obs_queue: queue.Queue = queue.Queue(maxsize=1)

        self.ctx = zmq.Context()

        # 任务指令: 启动时先尝试从共享文件加载，之后每次空闲 tick 刷新
        self.task_instruction = TASK_INSTRUCTION
        self._load_task_instruction()

        # ── 回放接管状态机: MODEL(默认,拉模型) / REPLAY(回放中) / PAUSED(播完等指令恢复) ──
        self._mode = "MODEL"
        self._mode_lock = threading.Lock()
        self._replay_targets = None   # 预加载好的关节回放目标序列, 未就绪前为 None
        threading.Thread(target=self._precompute_replays, daemon=True).start()

        # ── ROS 订阅 ──
        self.create_subscription(Float32MultiArray, '/model/observation_state', self.state_cb, 10)
        self.create_subscription(Bool, '/chunk_done', self.done_cb, 10)
        for topic, feature_key in CAMERA_MAPPING.items():
            self.create_subscription(
                Image, topic,
                lambda msg, k=feature_key: self.image_cb(msg, k),
                10,
            )

        # ── ROS 发布 ──
        self.action_pub = self.create_publisher(Float64MultiArray, '/arm_trajectory', 10)

        # ── 任务指令驱动的回放接管: 关节空间直接透传 (回零点 + 逐帧回放) ──
        self.joint_action_pub = self.create_publisher(Float64MultiArray, JOINT_ACTION_TOPIC, 10)
        self._joint_done = threading.Event()
        self.create_subscription(Bool, JOINT_DONE_TOPIC, self._on_joint_done, 10)

        self._shutdown = threading.Event()

        # ── 推理工作线程 ──
        threading.Thread(target=self._infer_worker, daemon=True).start()

        # ── 触发引擎: 100Hz 轮询 ──
        self.create_timer(0.01, self.tick)

        # ── 控制模式心跳日志 ──
        self.create_timer(MODE_LOG_INTERVAL_S, self._log_mode_periodic)

        self.get_logger().info("推理桥 (Chunk 模式) 已启动, 等待各话题数据接入...")
        self.get_logger().info(
            f"回放接管由 task_instruction.json 驱动: 指令为 '{INSTRUCTION_TAKE_ITEM}' 时模型控制, "
            f"变成 '{INSTRUCTION_PLACE_BASKET}' 或 '{INSTRUCTION_RING_BELL}' 时自动回放关节轨迹"
        )

    # ─────────────────────────── 回调 ───────────────────────────
    def state_cb(self, msg: Float32MultiArray):
        self.latest_state_8d = np.array(msg.data, dtype=np.float32)

    def done_cb(self, msg: Bool):
        if msg.data:
            self.get_logger().info("收到 Done, 解锁下一次推理")
            self.robot_is_busy = False

    def image_cb(self, msg: Image, feature_key: str):
        try:
            cv_image = self.bridge.imgmsg_to_cv2(msg, "rgb8")
            cv_image = cv2.resize(cv_image, (TARGET_W, TARGET_H), interpolation=cv2.INTER_AREA)
            self.latest_images[feature_key] = cv_image
        except Exception as e:
            self.get_logger().error(f"图像转换失败 ({feature_key}): {e}")

    # ────────────────────── 任务指令 ──────────────────────
    def _load_task_instruction(self):
        """从共享 JSON 文件刷新任务指令；文件不存在/读取失败时保留上一次的值。"""
        try:
            with open(INSTRUCTION_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
            instr = data.get("instruction")
            if instr and instr != self.task_instruction:
                self.get_logger().info(f"任务指令已更新: {instr}")
                self.task_instruction = instr
        except FileNotFoundError:
            pass
        except Exception as e:
            self.get_logger().warn(f"读取任务指令文件失败: {e}")

    # ────────────────────── 任务指令驱动的回放接管 ──────────────────────
    def _precompute_replays(self):
        """后台预加载关节回放目标; 纯 hdf5 读取+弧度转角度, 不连 SDK、不依赖机械臂当前位姿。"""
        try:
            self.get_logger().info("正在加载回放关节轨迹...")
            self._replay_targets = _load_replay_joint_targets(REPLAY_HDF5_1)
            self.get_logger().info(f"回放轨迹加载完成: {len(self._replay_targets)}点")
        except Exception as e:
            self.get_logger().error(f"回放轨迹加载失败: {e}")

    def _on_joint_done(self, msg: Bool):
        self._joint_done.set()

    def _log_mode_periodic(self):
        with self._mode_lock:
            mode = self._mode
        self.get_logger().info(
            f"[状态] 当前控制模式: {mode} (busy={self.robot_is_busy}, task_instruction='{self.task_instruction}')"
        )

    def _check_instruction_mode(self):
        """根据 task_instruction.json 里的最新指令自动切换 MODEL/REPLAY/PAUSED, 取代按键触发。

        只应在机械臂空闲 (robot_is_busy=False) 时调用, 避免打断正在执行中的动作 chunk。
        取物 -> 维持/恢复模型控制; 放篮子/摇铃 -> 触发一次回放, 播完停在 PAUSED 不会因为
        指令在这两者之间切换而重新播放; 只有指令变回取物才恢复模型控制。
        """
        self._load_task_instruction()
        with self._mode_lock:
            if self._mode == "MODEL" and self.task_instruction in REPLAY_TRIGGER_INSTRUCTIONS:
                if self._replay_targets is None:
                    self.get_logger().warn("指令要求回放, 但回放轨迹还没加载完, 暂时维持模型控制")
                    return
                self._mode = "REPLAY"
                self.robot_is_busy = True  # 回放期间占住令牌, 阻止 tick() 触发模型推理
                self.get_logger().info(
                    f">>> 指令切换为 '{self.task_instruction}': 暂停模型控制, 切换到回放模式 (先回零点, 再播放) <<<"
                )
                threading.Thread(target=self._run_replay_sequence, daemon=True).start()
            elif self._mode == "PAUSED" and self.task_instruction in MODE_CONTROL_INSTRUCTIONS:
                self._mode = "MODEL"
                self.robot_is_busy = False
                self.get_logger().info(f">>> 指令切换为 '{self.task_instruction}': 恢复模型(Chunk)控制 <<<")

    def _publish_joint_target(self, q_deg_and_gripper) -> bool:
        msg = Float64MultiArray()
        msg.data = np.asarray(q_deg_and_gripper, dtype=np.float64).tolist()
        return self._safe_publish(msg, self.joint_action_pub)

    def _go_home(self) -> bool:
        """回零点: 发一次性关节目标, 等 arm 节点执行完的 ack。gripper 沿用回放第一帧的值,
        避免回零点这一步意外触发夹爪动作。返回是否在超时内确认到位。"""
        gripper_at_start = float(self._replay_targets[0][7])
        home_target = HOME_TARGET_DEG + [gripper_at_start]
        self.get_logger().info(f">>> 回零点: {HOME_TARGET_DEG} <<<")
        self._joint_done.clear()
        if not self._publish_joint_target(home_target):
            return False
        return self._joint_done.wait(timeout=HOME_ACK_TIMEOUT_S)

    def _publish_joint_sequence(self, targets):
        period = REPLAY_PERIOD_S
        next_t = time.perf_counter()
        for q in targets:
            if self._shutdown.is_set() or not rclpy.ok():
                self.get_logger().warn("节点正在关闭, 中断当前回放序列")
                return
            next_t += period
            sleep_t = next_t - time.perf_counter()
            if sleep_t > 0:
                time.sleep(sleep_t)
            else:
                next_t = time.perf_counter()
            if not self._publish_joint_target(q):
                return

    def _run_replay_sequence(self):
        if not self._go_home():
            self.get_logger().error("回零点超时/失败, 中止回放, 恢复模型控制")
            with self._mode_lock:
                self._mode = "MODEL"
                self.robot_is_busy = False
            return

        self.get_logger().info(f">>> 回放开始: 关节轨迹 ({len(self._replay_targets)} 点) <<<")
        self._publish_joint_sequence(self._replay_targets)
        self.get_logger().info(
            f">>> 回放完成, 已停在原地, 等指令变回 '{INSTRUCTION_TAKE_ITEM}' 才恢复模型控制 <<<"
        )
        with self._mode_lock:
            self._mode = "PAUSED"
            # robot_is_busy 保持 True: PAUSED 期间不触发模型推理, 直到指令切回取物。

    # ─────────────────────────── 触发 ───────────────────────────
    def tick(self):
        with self._mode_lock:
            mode = self._mode
        if mode in ("REPLAY", "PAUSED"):
            return  # 回放/暂停期间不触发模型推理

        if self.robot_is_busy:
            return

        # 只有机械臂空闲时才检查指令是否要求切到回放, 避免打断正在执行中的 chunk。
        self._check_instruction_mode()
        with self._mode_lock:
            mode = self._mode
        if mode != "MODEL":
            return

        if self.latest_state_8d is None:
            return
        if any(img is None for img in self.latest_images.values()):
            return

        self.robot_is_busy = True
        obs = {
            "task": self.task_instruction,
            "state": _enc(self.latest_state_8d),
            "images": {k: _enc(v) for k, v in self.latest_images.items()},
        }
        try:
            self._obs_queue.put_nowait(obs)
        except queue.Full:
            self.robot_is_busy = False

    # ────────────────────── 推理工作线程 ──────────────────────
    def _make_socket(self):
        sock = self.ctx.socket(zmq.REQ)
        sock.setsockopt(zmq.LINGER, 0)
        sock.setsockopt(zmq.RCVTIMEO, ZMQ_RECV_TIMEOUT_MS)
        sock.connect(ZMQ_ADDR)
        return sock

    def _infer_worker(self):
        sock = self._make_socket()
        while rclpy.ok():
            try:
                obs = self._obs_queue.get(timeout=1.0)
            except queue.Empty:
                continue

            cur_instr = obs.get("task", self.task_instruction)
            self.get_logger().info(f"[正在执行指令] {cur_instr}")
            self.get_logger().info("发送观测至策略服务, 等待推理...")
            try:
                sock.send(pickle.dumps(obs))
                rep = pickle.loads(sock.recv())
            except Exception as e:
                self.get_logger().error(f"与策略服务通信失败: {e}")
                sock.close(0)
                sock = self._make_socket()
                self.robot_is_busy = False
                continue

            if not rep.get("ok"):
                self.get_logger().error(f"策略服务返回错误: {rep.get('error')}")
                self.robot_is_busy = False
                continue

            # 取前 CHUNK_STEPS 步，flatten 成一条消息一次性发出
            action_chunk = _dec(rep["action"])[:CHUNK_STEPS]   # [N, 8]
            out_msg = Float64MultiArray()
            out_msg.data = action_chunk.flatten().tolist()      # N×8 floats
            self._safe_publish(out_msg)
            self.get_logger().info(
                f"Chunk {action_chunk.shape} 已发布, 等待底层执行... [指令: {cur_instr}]")

    def _safe_publish(self, msg, publisher=None) -> bool:
        """发布失败 (通常是节点正在关闭, publisher context 已失效) 时安静返回 False,
        不让后台线程抛出未捕获异常刷屏。默认发到 /arm_trajectory, 也可传别的 publisher。"""
        publisher = publisher or self.action_pub
        try:
            publisher.publish(msg)
            return True
        except Exception as e:
            self.get_logger().warn(f"发布失败 (节点可能正在关闭): {e}")
            return False

    def destroy_node(self):
        self._shutdown.set()
        try:
            self.ctx.term()
        except Exception:
            pass
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = InferBridgeNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info("收到终止信号, 关闭推理桥...")
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
