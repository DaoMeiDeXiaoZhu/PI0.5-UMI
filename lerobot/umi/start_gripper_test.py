#!/usr/bin/env python3
"""最小夹爪启动 + 开合测试（不启相机 / 机械臂 / 推理）。

对应 start_infer.sh 夹爪两段:
  1) serial_gripper_imu  ← 串口 /dev/ttyUSB60 写电机
  2) /gripper/ctrl       ← 本脚本直接发 Gripper（跳过 ctrl_gripper）

用法:
  source /opt/ros/humble/setup.bash
  source ~/lerobot/umi/pika_ros/install/setup.bash
  python3 start_gripper_test.py              # 自动开合
  python3 start_gripper_test.py --val 0.04   # 全开约 4cm
  python3 start_gripper_test.py --interactive
  python3 start_gripper_test.py --no-hw      # 硬件已在别处启动时只发指令
"""

from __future__ import annotations

import argparse
import atexit
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import rclpy
from data_msgs.msg import Gripper
from rclpy.node import Node

SCRIPT_DIR = Path(__file__).resolve().parent
PIKA_INSTALL = SCRIPT_DIR / "pika_ros" / "install"
SERIAL_PORT = "/dev/ttyUSB60"

# (距离/米, 持续秒, 描述)  — 量程约 0.0(合) ~ 0.1(开)
AUTO_SEQUENCE = [
    (0.04,  2.0, "全开 0.04m"),
    (0.02,  2.0, "半开 0.02m"),
    (0.005, 2.0, "夹紧 0.005m"),
    (0.00,  2.0, "全合 0.00m"),
    (0.04,  2.0, "回到全开"),
]

_hw_proc: subprocess.Popen | None = None


def ensure_serial(port: str = SERIAL_PORT) -> None:
    """确保 CH340 → /dev/ttyUSB60（serial_gripper_imu 仅在 60/61 开 isGripper）。"""
    if not os.path.exists(port):
        print(f"[串口] 创建 udev symlink → {port}")
        subprocess.run(
            [
                "sudo", "sh", "-c",
                'echo \'KERNEL=="ttyUSB*", ATTRS{idVendor}=="1a86", ATTRS{idProduct}=="7522", '
                'MODE:="0777", SYMLINK+="ttyUSB60"\' > /etc/udev/rules.d/gripper_serial.rules',
            ],
            check=False,
        )
        subprocess.run(["sudo", "udevadm", "control", "--reload-rules"], check=False)
        subprocess.run(["sudo", "udevadm", "trigger"], check=False)
        time.sleep(1.0)

    subprocess.run("sudo chmod a+rw /dev/ttyUSB* 2>/dev/null || true", shell=True, check=False)

    if not os.path.exists(port):
        print(f"错误: 找不到 {port}，请确认夹爪 USB 已插入 (CH340 1a86:7522)")
        subprocess.run(["ls", "-l", "/dev/ttyUSB*"], check=False)
        sys.exit(1)

    real = os.path.realpath(port)
    print(f"[串口] 就绪 {port} → {real}")


def start_hw(port: str = SERIAL_PORT) -> subprocess.Popen:
    """后台启动 serial_gripper_imu（不启相机）。"""
    global _hw_proc
    setup = (
        "source /opt/ros/humble/setup.bash && "
        f"source {PIKA_INSTALL}/setup.bash && "
        "ros2 run sensor_tools serial_gripper_imu --ros-args "
        "-r __node:=serial_gripper_imu "
        f"-p serial_port:={port} "
        "-p joint_name:=center_joint "
        "-p motor_current_limit:=1000.0 "
        "-p motor_current_redundancy:=500.0 "
        "-p mit_mode:=true "
        "-p ctrl_rate:=50.0"
    )
    print("[硬件] 启动 serial_gripper_imu ...")
    _hw_proc = subprocess.Popen(
        ["bash", "-lc", setup],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        preexec_fn=os.setsid,
    )
    time.sleep(2.5)
    if _hw_proc.poll() is not None:
        out = _hw_proc.stdout.read().decode(errors="replace") if _hw_proc.stdout else ""
        print("错误: serial_gripper_imu 启动失败\n", out)
        sys.exit(1)
    print(f"[硬件] pid={_hw_proc.pid}")
    return _hw_proc


def stop_hw() -> None:
    global _hw_proc
    if _hw_proc is None:
        return
    print("[硬件] 停止 serial_gripper_imu")
    try:
        os.killpg(os.getpgid(_hw_proc.pid), signal.SIGTERM)
    except (ProcessLookupError, OSError):
        pass
    try:
        _hw_proc.wait(timeout=3)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(os.getpgid(_hw_proc.pid), signal.SIGKILL)
        except (ProcessLookupError, OSError):
            pass
    _hw_proc = None


class GripperTestNode(Node):
    """直接发 /gripper/ctrl，与 ctrl_gripper.py 输出格式一致。"""

    def __init__(self):
        super().__init__("gripper_start_test")
        self.pub = self.create_publisher(Gripper, "/gripper/ctrl", 10)
        self.create_subscription(Gripper, "/gripper/data", self._on_data, 10)
        self.last_data: Gripper | None = None
        self.get_logger().info("测试节点就绪 → /gripper/ctrl")

    def _on_data(self, msg: Gripper):
        self.last_data = msg

    def send(self, distance: float, enable: bool = True):
        msg = Gripper()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "gripper_link"
        msg.distance = float(distance)
        msg.angle = float(distance) * 17.1  # 与 ctrl_gripper.py 一致
        msg.effort = 0.0
        msg.velocity = 0.0
        msg.enable = enable
        msg.set_zero = False
        self.pub.publish(msg)
        fb = ""
        if self.last_data is not None:
            print(self.last_data.distance)
            fb = f"  feedback_dist={self.last_data.distance:.4f}"
            print
        self.get_logger().info(f"send distance={distance:.4f}m enable={enable}{fb}")

    def hold(self, distance: float, seconds: float, rate_hz: float = 30.0):
        period = 1.0 / rate_hz
        deadline = time.time() + seconds
        while time.time() < deadline and rclpy.ok():
            self.send(distance)
            rclpy.spin_once(self, timeout_sec=period)


def run_auto(node: GripperTestNode):
    print("\n=== 自动开合序列 ===")
    for dist, hold, desc in AUTO_SEQUENCE:
        print(f"▶ {desc}")
        node.hold(dist, hold)
    print("✓ 完成")


def run_single(node: GripperTestNode, val: float):
    print(f"▶ 单次指令 distance={val:.4f}m")
    node.hold(val, 1.0)
    print("✓ 完成")


def run_interactive(node: GripperTestNode):
    print("\n=== 交互模式 ===")
    print("输入距离(米): 0.04=全开, 0.0=全合, q=退出")
    while rclpy.ok():
        rclpy.spin_once(node, timeout_sec=0.01)
        try:
            raw = input("distance(m) > ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if raw.lower() == "q":
            break
        try:
            node.hold(float(raw), 0.5)
        except ValueError:
            print("请输入数字")


def main():
    parser = argparse.ArgumentParser(description="最小夹爪启动与开合测试")
    parser.add_argument("--val", type=float, default=None, help="发送单个距离(米)后退出")
    parser.add_argument("--interactive", action="store_true", help="交互输入距离")
    parser.add_argument("--no-hw", action="store_true", help="不启动 serial_gripper_imu")
    parser.add_argument("--port", default=SERIAL_PORT, help="串口路径，默认 /dev/ttyUSB60")
    args = parser.parse_args()

    if not args.no_hw:
        ensure_serial(args.port)
        start_hw(args.port)
        atexit.register(stop_hw)

    rclpy.init()
    node = GripperTestNode()
    time.sleep(0.5)
    rclpy.spin_once(node, timeout_sec=0.1)

    try:
        if args.val is not None:
            run_single(node, args.val)
        elif args.interactive:
            run_interactive(node)
        else:
            run_auto(node)
    except KeyboardInterrupt:
        print("\n中断")
    finally:
        node.destroy_node()
        rclpy.shutdown()
        stop_hw()


if __name__ == "__main__":
    main()
