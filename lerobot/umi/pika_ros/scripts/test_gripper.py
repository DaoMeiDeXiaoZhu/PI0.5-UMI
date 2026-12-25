#!/usr/bin/env python3
"""
test_gripper.py  夹爪控制链路测试脚本

测试方法:
    source /opt/ros/humble/setup.bash
    python3 test_gripper.py            # 自动走一遍开合序列
    python3 test_gripper.py --val 0.03 # 发送单个指定距离值(米)
    python3 test_gripper.py --interactive  # 交互模式，手动输入值

确保 ctrl_gripper.py 节点已启动，否则用 --direct 直接发 /gripper/ctrl
"""

import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32
from data_msgs.msg import Gripper
import time
import argparse
import sys

# 测试序列: (距离/米, 持续秒, 描述)
AUTO_SEQUENCE = [
    (0.04,  2.0, "全开 (0.04m = 4cm)"),
    (0.02,  2.0, "半开 (0.02m = 2cm)"),
    (0.005, 2.0, "夹紧 (0.005m = 5mm)"),
    (0.00,  2.0, "全合 (0.00m)"),
    (0.04,  2.0, "回到全开"),
]


class GripperTester(Node):
    def __init__(self, direct=False):
        super().__init__('gripper_tester')
        self.direct = direct

        # 发给 ctrl_gripper.py 的指令话题
        self.hw_pub = self.create_publisher(Float32, '/hardware/gripper_cmd', 10)
        # 直接发 /gripper/ctrl（绕过 ctrl_gripper.py）
        self.ctrl_pub = self.create_publisher(Gripper, '/gripper/ctrl', 10)

        # 监听 ctrl_gripper.py 实际发出的内容
        self.create_subscription(Gripper, '/gripper/ctrl', self._monitor_cb, 10)

        self.last_received = None
        self.get_logger().info(
            f"夹爪测试节点启动  mode={'direct→/gripper/ctrl' if direct else '/hardware/gripper_cmd'}"
        )

    def _monitor_cb(self, msg: Gripper):
        self.last_received = msg
        self.get_logger().info(
            f"[监听] /gripper/ctrl  distance={msg.distance:.4f}m  "
            f"enable={msg.enable}  angle={msg.angle:.3f}"
        )

    def send(self, distance: float, enable: bool = True):
        if self.direct:
            msg = Gripper()
            msg.header.stamp = self.get_clock().now().to_msg()
            msg.header.frame_id = 'gripper_link'
            msg.distance = float(distance)
            msg.enable   = enable
            msg.angle    = 0.0
            msg.effort   = 0.0
            msg.velocity = 0.0
            msg.set_zero = False
            self.ctrl_pub.publish(msg)
            self.get_logger().info(f"[发送→/gripper/ctrl] distance={distance:.4f}m  enable={enable}")
        else:
            msg = Float32()
            msg.data = float(distance)
            self.hw_pub.publish(msg)
            self.get_logger().info(f"[发送→/hardware/gripper_cmd] value={distance:.4f}")


def run_auto(node, args):
    print("\n=== 自动测试序列 ===")
    for dist, hold, desc in AUTO_SEQUENCE:
        print(f"\n▶ {desc}")
        node.send(dist)
        deadline = time.time() + hold
        while time.time() < deadline:
            rclpy.spin_once(node, timeout_sec=0.05)
    print("\n✓ 自动序列完成")


def run_single(node, val):
    print(f"\n▶ 发送单次指令: distance={val:.4f}m")
    node.send(val)
    for _ in range(20):   # 持续发布 1s 确保送达
        rclpy.spin_once(node, timeout_sec=0.05)
        node.send(val)
    print("✓ 完成")


def run_interactive(node):
    print("\n=== 交互模式 ===")
    print("输入夹爪距离(米)，例如: 0.04 = 4cm全开, 0.005 = 5mm夹紧, q = 退出")
    while rclpy.ok():
        rclpy.spin_once(node, timeout_sec=0.01)
        try:
            raw = input("distance(m) > ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if raw.lower() == 'q':
            break
        try:
            val = float(raw)
            node.send(val)
        except ValueError:
            print("请输入数字")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--val',         type=float, default=None,
                        help='发送单个距离值(米)后退出')
    parser.add_argument('--interactive', action='store_true',
                        help='交互模式，手动输入每次的距离值')
    parser.add_argument('--direct',      action='store_true',
                        help='直接发 /gripper/ctrl，绕过 ctrl_gripper.py')
    args = parser.parse_args()

    rclpy.init()
    node = GripperTester(direct=args.direct)

    # 等待话题连接建立
    time.sleep(0.5)
    rclpy.spin_once(node, timeout_sec=0.1)

    try:
        if args.val is not None:
            run_single(node, args.val)
        elif args.interactive:
            run_interactive(node)
        else:
            run_auto(node, args)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
