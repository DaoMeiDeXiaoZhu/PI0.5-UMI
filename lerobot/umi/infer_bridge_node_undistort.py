#!/usr/bin/env python3
"""
infer_bridge_node_undistort.py  (运行于系统 Python 3.10 + ROS 2 Humble)

与 infer_bridge_node.py 的区别:
  鱼眼相机图像在 resize 之前先经过去畸变处理 (cv2.fisheye.initUndistortRectifyMap +
  cv2.remap), 标定参数来自 pika_ros/scripts/fisheye_undistort.py。
  非鱼眼相机保持原有处理流程。
"""

import queue
import pickle
import threading

import cv2
import numpy as np
import zmq
import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32MultiArray, Float64MultiArray, Bool
from sensor_msgs.msg import Image
from cv_bridge import CvBridge

TARGET_W, TARGET_H = 224, 224
ZMQ_ADDR = "tcp://127.0.0.1:5555"
ZMQ_RECV_TIMEOUT_MS = 15000

TASK_INSTRUCTION = "Take the item from the table and place it in the basket"

CAMERA_MAPPING = {
    '/camera_fisheye/color/image_raw': 'observation.images.pika_fish_l',
    '/camera/color/image_raw':         'observation.images.pika_depth_l',
}

# 哪些特征键对应鱼眼相机, 需要去畸变
FISHEYE_FEATURE_KEYS = {'observation.images.pika_fish_l'}

# ── 鱼眼标定参数 (来自 fisheye_undistort.py) ────────────────────────────────
_K = np.array([[201.89752656,   0.,         305.20820896],
               [  0.,         201.78242147, 239.99741893],
               [  0.,           0.,           1.        ]])
_D = np.array([[-0.02888546, 0.01593145, -0.00734619, 0.00067358]])

_IMAGE_SIZE   = (640, 480)   # 相机输入分辨率 (width, height)
_OUTPUT_FOCAL = 200          # 等效焦距: 调大视野变窄边缘拉伸少, 调小视野变宽边缘拉伸多

def _build_undistort_maps():
    ow, oh = _IMAGE_SIZE
    K_new = np.array([[_OUTPUT_FOCAL, 0.,           ow / 2],
                      [0.,           _OUTPUT_FOCAL, oh / 2],
                      [0.,           0.,            1.    ]])
    map1, map2 = cv2.fisheye.initUndistortRectifyMap(
        _K, _D, np.eye(3), K_new, (ow, oh), cv2.CV_16SC2
    )
    return map1, map2

_UNDISTORT_MAP1, _UNDISTORT_MAP2 = _build_undistort_maps()


# ── numpy 编解码 (同 infer_bridge_node.py, bridge/server 两端须一致) ──────────
def _enc(a):
    a = np.ascontiguousarray(a)
    return {"b": a.tobytes(), "d": str(a.dtype), "s": tuple(a.shape)}


def _dec(t):
    return np.frombuffer(t["b"], dtype=np.dtype(t["d"])).reshape(t["s"]).copy()


class InferBridgeUndistortNode(Node):
    def __init__(self):
        super().__init__('infer_bridge_undistort_node')
        self.bridge = CvBridge()

        self.robot_is_busy = False
        self.latest_state_8d = None
        self.latest_images = {key: None for key in CAMERA_MAPPING.values()}
        self._obs_queue: queue.Queue = queue.Queue(maxsize=1)
        self.ctx = zmq.Context()

        self.create_subscription(Float32MultiArray, '/model/observation_state', self.state_cb, 10)
        self.create_subscription(Bool, '/chunk_done', self.done_cb, 10)
        for topic, feature_key in CAMERA_MAPPING.items():
            self.create_subscription(
                Image, topic,
                lambda msg, k=feature_key: self.image_cb(msg, k),
                10,
            )

        self.action_pub = self.create_publisher(Float64MultiArray, '/arm_trajectory', 10)

        threading.Thread(target=self._infer_worker, daemon=True).start()

        self.create_timer(0.01, self.tick)
        self.get_logger().info("推理桥 (去畸变版) 已启动, 等待各话题数据接入...")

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

            if feature_key in FISHEYE_FEATURE_KEYS:
                # 去畸变: remap 使用预计算的查找表
                cv_image = cv2.remap(
                    cv_image, _UNDISTORT_MAP1, _UNDISTORT_MAP2,
                    cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT,
                    borderValue=0,
                )

            cv_image = cv2.resize(cv_image, (TARGET_W, TARGET_H), interpolation=cv2.INTER_AREA)
            self.latest_images[feature_key] = cv_image  # uint8 [H,W,3] RGB
        except Exception as e:
            self.get_logger().error(f"图像处理失败 ({feature_key}): {e}")

    # ─────────────────────────── 触发 ───────────────────────────
    def tick(self):
        if self.robot_is_busy:
            return
        if self.latest_state_8d is None:
            return
        if any(img is None for img in self.latest_images.values()):
            return

        self.robot_is_busy = True
        obs = {
            "task": TASK_INSTRUCTION,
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

            action = _dec(rep["action"])[:1]
            out_msg = Float64MultiArray()
            out_msg.data = action.flatten().tolist()
            self.action_pub.publish(out_msg)
            self.get_logger().info(f"Chunk ({action.shape}) 已发布, 等待底层执行...")

    def destroy_node(self):
        try:
            self.ctx.term()
        except Exception:
            pass
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = InferBridgeUndistortNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info("收到终止信号, 关闭推理桥...")
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
