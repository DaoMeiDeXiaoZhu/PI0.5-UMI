#!/usr/bin/env python3
"""
test_axes.py  —  依次沿 FK body-frame X / Y / Z 正方向各移动 10 cm
用于确认 arm_control_node 的坐标轴方向是否与预期一致。

运行（ROS 2 环境）:
    source /opt/ros/humble/setup.bash
    python3 test_axes.py
"""

import time
import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64MultiArray, Bool
import numpy as np

CHUNK_SIZE   = 8       # 必须与 arm_control_node.py POINTS_PER_MSG 一致
DIM          = 8
STEP_M       = 0.10 / CHUNK_SIZE   # 每步平移距离 (10 cm / 8 步 = 1.25 cm)
GRIPPER_KEEP = 0.0     # 夹爪保持关闭（不发夹爪指令影响）

ACTION_TOPIC = '/arm_trajectory'
DONE_TOPIC   = '/chunk_done'


def make_chunk(axis: int) -> np.ndarray:
    """
    生成一个 [CHUNK_SIZE, 8] 的 chunk。
    axis: 0=X, 1=Y, 2=Z  (body-frame 正方向)
    每步：纯平移，无旋转（单位四元数 [0,0,0,1]）
    """
    chunk = np.zeros((CHUNK_SIZE, DIM))
    chunk[:, axis]  = STEP_M          # 平移分量
    chunk[:, 6]     = 1.0             # qw = 1（单位四元数，无旋转）
    chunk[:, 7]     = GRIPPER_KEEP
    return chunk


class AxesTestNode(Node):
    def __init__(self):
        super().__init__('axes_test_node')

        self.action_pub = self.create_publisher(Float64MultiArray, ACTION_TOPIC, 10)
        self.create_subscription(Bool, DONE_TOPIC, self._done_cb, 10)

        self.step      = 0           # 0→X, 1→Y, 2→Z, 3→完成
        self.waiting   = False
        self.finished  = False

        AXES = ['X', 'Y', 'Z']
        self.axis_names = AXES

        self.get_logger().info("轴测试节点就绪，1 秒后开始...")
        self.create_timer(1.0, self._start)
        self._started = False

    def _start(self):
        if not self._started:
            self._started = True
            self._send_next()

    def _done_cb(self, msg: Bool):
        if msg.data and self.waiting:
            self.waiting = False
            self.get_logger().info("✅ Done 收到，等待 30 秒...")
            self.create_timer(30.0, self._on_pause_done)

    def _on_pause_done(self):
        self._send_next()

    def _send_next(self):
        if self.step >= 3:
            self.get_logger().info("🏁 三轴测试完成")
            self.finished = True
            return

        axis_name = self.axis_names[self.step]
        chunk     = make_chunk(self.step)

        out = Float64MultiArray()
        out.data = chunk.flatten().tolist()
        self.action_pub.publish(out)

        self.get_logger().info(
            f"📤 Chunk {self.step+1}/3: 沿 {axis_name} 正方向移动 10 cm "
            f"（每步 {STEP_M*100:.2f} cm × {CHUNK_SIZE} 步）"
        )
        self.waiting = True
        self.step   += 1


def main():
    rclpy.init()
    node = AxesTestNode()
    try:
        while rclpy.ok() and not node.finished:
            rclpy.spin_once(node, timeout_sec=0.05)
    except KeyboardInterrupt:
        print("用户中断")
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
