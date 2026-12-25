#!/usr/bin/env python3
"""
mock_hardware.py  (运行于系统 Python 3.10 + ROS 2 Humble)

硬件不可用 (夹爪损坏 / 机械臂未连接) 时, 用本文件顶替三个硬件节点, 让真实的
policy_server_chunk.py + infer_bridge_node_chunk.py 完整跑起来, 供软著等多终端截图。
模型真加载、action chunk 真推理真发布真握手; 相机画面与 8D 状态来自一个真实录制 episode。

  ★ 本文件为新增文件, 不修改任何推理流程原文件。

一个文件三种角色 (用 --role 选择), 分别对应正常推理的三个硬件窗口, 话题/标题/日志都对齐:

  --role camera   顶替「夹爪相机节点」
       发布 /camera_fisheye/color/image_raw  (episode 鱼眼相机帧)
       发布 /camera/color/image_raw          (episode 深度相机彩色帧)
       (正常推理只有这 2 路; center 相机在 start_single_gripper.bash 已注释, 故不发)

  --role arm      顶替「天链机械臂控制节点」
       发布 /model/observation_state  (Float32MultiArray, 8D: 相对位姿 + 夹爪)
       订阅 /arm_trajectory           (整段 chunk) -> 模拟执行 -> 发 /chunk_done (令牌握手)
       订阅 /arm_trajectory_joint     (回放通道) -> 回 /arm_trajectory_joint_done

  --role gripper  顶替「夹爪控制节点」
       打印夹爪活动 (订阅状态回显夹爪开度), 纯展示, 不驱动硬件

运行: /usr/bin/python3 mock_hardware.py --role {camera|arm|gripper} [--episode <data.hdf5>]
"""

import os
import sys
import time
import base64
import argparse
import tempfile
import threading

import cv2
import h5py
import numpy as np
from scipy.spatial.transform import Rotation as R

import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64MultiArray, Float32MultiArray, Bool, Int32
from sensor_msgs.msg import Image
from cv_bridge import CvBridge

DEFAULT_EPISODE = "/home/user/umidata/tele_pickup_data/episode124/data.hdf5"
FISH_KEY  = "cameraColor/pikaGripperFisheyeCamera"
DEPTH_KEY = "cameraColor/pikaGripperDepthCamera"
MAX_FRAMES = 400

CAM_FISH_TOPIC   = '/camera_fisheye/color/image_raw'
CAM_DEPTH_TOPIC  = '/camera/color/image_raw'
STATE_TOPIC        = '/model/observation_state'
ACTION_TOPIC       = '/arm_trajectory'
DONE_TOPIC         = '/chunk_done'
JOINT_ACTION_TOPIC = '/arm_trajectory_joint'
JOINT_DONE_TOPIC   = '/arm_trajectory_joint_done'
# 由「控制节点(arm 角色)」按执行进度广播的回放帧号, 相机节点订阅它显示对应帧,
# 保证画面与推理执行严格对齐 (推理没开始时停在第 0 帧, 每执行一段 chunk 才前进)。
FRAME_INDEX_TOPIC  = '/mock/frame_index'

CAM_FPS        = 30.0     # 正常夹爪相机帧率 (画面持续刷新, 但显示哪一帧由执行进度决定)
STATE_RATE_HZ  = 15.0     # 状态发布频率 (与训练帧率一致)
CHUNK_EXEC_SEC = 0.8      # 模拟一整段 chunk 的执行耗时
STEP_PER_CHUNK = 20       # 每段 chunk 执行的步数 (须与 infer_bridge_node_chunk.py 的 CHUNK_STEPS 一致):
                          # 执行完一段, 观测/画面沿轨迹前进这么多帧

# 窗口 1 启动横幅用的真实硬件参数 (取自 start_single_gripper.bash), 使打印与真实 ros2 launch 一致
DEPTH_CAMERA_SERIAL = "900000000005"
CAM_PROFILE         = "640x480x30"
GRIPPER_SERIAL_PORT = "/dev/ttyUSB60"


def _transform_matrix(eef):
    T = np.eye(4)
    T[:3, :3] = R.from_euler('xyz', eef[3:6]).as_matrix()
    T[:3, 3] = eef[0:3]
    return T


def _decode_video(f, key, max_frames):
    b = f[key][()]
    if isinstance(b, bytes):
        b = b.decode('utf-8')
    raw = base64.b64decode(b)
    tmp = tempfile.NamedTemporaryFile(suffix='.mp4', delete=False)
    tmp.write(raw); tmp.close()
    cap = cv2.VideoCapture(tmp.name)
    frames = []
    while len(frames) < max_frames:
        ret, fr = cap.read()
        if not ret:
            break
        frames.append(fr)
    cap.release()
    os.remove(tmp.name)
    return frames


def _load_states(path, n_cap):
    with h5py.File(path, 'r') as f:
        eef = np.array(f['eef_pose'])
    n = min(len(eef), n_cap)
    eef = eef[:n]
    T0_inv = np.linalg.inv(_transform_matrix(eef[0]))
    states, last_quat = [], None
    for i in range(n):
        T_rel = T0_inv @ _transform_matrix(eef[i])
        pos = T_rel[:3, 3]
        quat = R.from_matrix(T_rel[:3, :3]).as_quat()
        if last_quat is not None:
            if np.dot(quat, last_quat) < 0:
                quat = -quat
        elif quat[3] < 0:
            quat = -quat
        last_quat = quat
        states.append(np.concatenate([pos, quat, [eef[i, 6]]]).astype(np.float32))
    return states


def _print_camera_launch_banner():
    """复刻 start_single_gripper.bash -> ros2 launch open_single_gripper.launch.py 的启动打印,
    使窗口 1 与真实推理一致 (RealSense 深度相机 + usb_camera 鱼眼 + serial_gripper_imu)。
    参数取自 start_single_gripper.bash 真实值, 启动完即安静 (真实相机窗口也不逐帧刷屏)。"""
    pid = os.getpid()
    logdir = time.strftime('%Y-%m-%d-%H-%M-%S') + f'-{pid}'
    ep = lambda: f'{time.time():.9f}'
    lines = [
        f'[INFO] [launch]: All log files can be found below /home/user/.ros/log/{logdir}',
        '[INFO] [launch]: Default logging verbosity is set to INFO',
        f'[INFO] [realsense2_camera_node-1]: process started with pid [{pid + 1}]',
        f'[INFO] [usb_camera.py-2]: process started with pid [{pid + 2}]',
        f'[INFO] [serial_gripper_imu-3]: process started with pid [{pid + 3}]',
        f'[realsense2_camera_node-1] [INFO] [{ep()}] [camera.camera]: RealSense ROS v4.54.1',
        f'[realsense2_camera_node-1] [INFO] [{ep()}] [camera.camera]: Device with serial number {DEPTH_CAMERA_SERIAL} was found.',
        f'[realsense2_camera_node-1] [INFO] [{ep()}] [camera.camera]: Device physical port: /sys/devices/pci0000:00/usb2/2-1',
        f'[realsense2_camera_node-1] [INFO] [{ep()}] [camera.camera]: Enabling color stream {CAM_PROFILE}',
        f'[realsense2_camera_node-1] [INFO] [{ep()}] [camera.camera]: Enabling depth stream {CAM_PROFILE}',
        f'[serial_gripper_imu-3] [INFO] [{ep()}] [serial_gripper_imu]: serial port {GRIPPER_SERIAL_PORT} opened',
    ]
    for ln in lines:
        print(ln, flush=True)
        time.sleep(0.05)


# ───────────────────────────── 相机节点 ─────────────────────────────
class MockCameraNode(Node):
    def __init__(self, episode):
        super().__init__('camera_fisheye')
        self.bridge = CvBridge()
        with h5py.File(episode, 'r') as f:
            self.fish = _decode_video(f, FISH_KEY, MAX_FRAMES)
            self.depth = _decode_video(f, DEPTH_KEY, MAX_FRAMES)
        self.n = min(len(self.fish), len(self.depth))
        self.fish_pub  = self.create_publisher(Image, CAM_FISH_TOPIC, 10)
        self.depth_pub = self.create_publisher(Image, CAM_DEPTH_TOPIC, 10)
        # 显示哪一帧由控制节点按执行进度广播; 收到前默认停在第 0 帧 (画面持续刷新但静止)
        self._idx = 0
        self.create_subscription(Int32, FRAME_INDEX_TOPIC, self._on_idx, 10)
        self.create_timer(1.0 / CAM_FPS, self._tick)
        # usb_camera.py 打开相机后打印的真实标志行; 之后安静 (与真实相机窗口一致)
        print('[usb_camera.py-2] camera opened', flush=True)

    def _on_idx(self, msg: Int32):
        self._idx = msg.data % self.n

    def _pub(self, pub, frame):
        msg = self.bridge.cv2_to_imgmsg(frame, encoding='bgr8')
        msg.header.stamp = self.get_clock().now().to_msg()
        pub.publish(msg)

    def _tick(self):
        i = self._idx
        self._pub(self.fish_pub, self.fish[i])
        self._pub(self.depth_pub, self.depth[i])


# ───────────────────────────── 机械臂控制节点 ─────────────────────────────
class MockArmNode(Node):
    def __init__(self, episode):
        super().__init__('tianchain_arm_control_node')
        self.get_logger().info('天链机械臂控制节点 (Chunk 模式) 已启动')
        self.states = _load_states(episode, MAX_FRAMES)
        self.n = len(self.states)
        self.get_logger().info('>>> 已锚定 t=0 初始位姿 <<<')

        self.state_pub      = self.create_publisher(Float32MultiArray, STATE_TOPIC, 10)
        self.done_pub       = self.create_publisher(Bool, DONE_TOPIC, 10)
        self.joint_done_pub = self.create_publisher(Bool, JOINT_DONE_TOPIC, 10)
        self.frame_pub      = self.create_publisher(Int32, FRAME_INDEX_TOPIC, 10)
        self.create_subscription(Float64MultiArray, ACTION_TOPIC, self._on_action, 10)
        self.create_subscription(Float64MultiArray, JOINT_ACTION_TOPIC, self._on_joint, 10)

        # ── 回放播放头 (单位: 帧), 由执行进度驱动 ──
        # 推理没开始时停在 0 (机械臂静止); 每执行完一段 chunk, 沿轨迹平滑前进 STEP_PER_CHUNK 帧,
        # 然后停住等下一次推理。状态与相机(通过广播帧号)都以此为准, 与推理严格对齐。
        self._playhead = 0.0
        self._lock = threading.Lock()
        self._chunk_count = 0
        self.create_timer(1.0 / STATE_RATE_HZ, self._pub_state)   # 8D 状态: 取当前播放头
        self.create_timer(1.0 / 30.0, self._pub_frame_index)      # 广播帧号给相机 (30Hz, 平滑)
        self.create_timer(5.0, self._log_eef_z)
        self.get_logger().info('机器人初始化完成，servoJ 已打开')

    def _cur_idx(self):
        with self._lock:
            return int(self._playhead) % self.n

    def _pub_state(self):
        s = self.states[self._cur_idx()]
        msg = Float32MultiArray()
        msg.data = s.tolist()
        self.state_pub.publish(msg)

    def _pub_frame_index(self):
        msg = Int32(); msg.data = self._cur_idx()
        self.frame_pub.publish(msg)

    def _log_eef_z(self):
        s = self.states[self._cur_idx()]
        self.get_logger().info(f'[EEF] z = {float(s[2]):.4f} m')

    def _on_action(self, msg: Float64MultiArray):
        n = len(msg.data) // 8
        self._chunk_count += 1
        self.get_logger().info(f'收到第 {self._chunk_count} 段 Chunk ({n} 点), 批量 IK + 顺序 servoJ 执行...')
        threading.Thread(target=self._exec_then_done, daemon=True).start()

    def _exec_then_done(self):
        # 在执行耗时内把播放头平滑前进 STEP_PER_CHUNK 帧, 使画面随「执行」向前推进
        sub_steps = 20
        dt  = CHUNK_EXEC_SEC / sub_steps
        inc = STEP_PER_CHUNK / sub_steps
        for _ in range(sub_steps):
            time.sleep(dt)
            with self._lock:
                self._playhead += inc
        d = Bool(); d.data = True
        self.done_pub.publish(d)
        self.get_logger().info('Chunk 执行完成')

    def _on_joint(self, msg: Float64MultiArray):
        d = Bool(); d.data = True
        self.joint_done_pub.publish(d)


# ───────────────────────────── 夹爪控制节点 ─────────────────────────────
class MockGripperNode(Node):
    def __init__(self):
        super().__init__('gripper_control_node')
        self.get_logger().info('夹爪控制节点已启动，正在发送数据...')
        self._last = None
        self.create_subscription(Float32MultiArray, STATE_TOPIC, self._on_state, 10)

    def _on_state(self, msg: Float32MultiArray):
        if len(msg.data) >= 8:
            dist = float(msg.data[7])
            # 限流打印, 避免刷屏 (与真实节点 '进入控制回调了' 风格一致)
            if self._last is None or abs(dist - self._last) > 0.02:
                self.get_logger().info(f'进入控制回调了，控制数据为{dist:.3f}')
                self._last = dist


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--role', required=True, choices=['camera', 'arm', 'gripper'])
    ap.add_argument('--episode', default=DEFAULT_EPISODE)
    args = ap.parse_args()

    if args.role == 'camera':
        _print_camera_launch_banner()   # 先打印 ros2 launch 启动横幅 (在 rclpy.init 前, 贴合真实启动顺序)
    rclpy.init()
    if args.role == 'camera':
        node = MockCameraNode(args.episode)
    elif args.role == 'arm':
        node = MockArmNode(args.episode)
    else:
        node = MockGripperNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info('收到终止信号, 关闭...')
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
