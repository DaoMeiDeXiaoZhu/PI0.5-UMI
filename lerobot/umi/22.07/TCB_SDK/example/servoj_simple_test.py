#!/usr/bin/env python3
"""
servoj_simple_test.py

直接从 test3.py 的 demo_servoJ 提取，验证 servoJ 能否正常控制。
运动内容：关节1从0°累加到60°，每步1°，10ms一次。
"""
import os
import sys
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
SDK_DIR = os.path.join(_HERE, "天链机器人-机械臂SDK(Python)/Python/Linux/x86/2403_SDK_x86")
sys.path.insert(0, SDK_DIR)
import nrc_interface as nrc

ROBOT_IP   = "192.0.2.13"
SERVO_PORT = "7000"

vmax = [60, 60, 60, 60, 60, 60, 60]
amax = [3000, 3000, 3000, 3000, 3000, 3000, 3000]
jmax = [50000, 50000, 50000, 50000, 50000, 50000, 50000]

def main():
    socket_fd = nrc.connect_robot(ROBOT_IP, SERVO_PORT)
    if socket_fd <= 0:
        print(f"连接失败: socket_fd={socket_fd}")
        return
    print(f"连接成功: socket_fd={socket_fd}")

    nrc.set_servo_state(socket_fd, 1)
    time.sleep(1)
    nrc.set_current_mode(socket_fd, 2)
    nrc.set_speed(socket_fd, 30)
    nrc.set_servo_poweron(socket_fd)

    nrc.open_servoJ(socket_fd, vmax, amax, jmax)
    print("打开关节跟踪模式")

    time.sleep(0.2)

    input("按 Enter 开始运动（关节1 累加60°）...")

    q = [0, 0, 0, 0, 0, 0, 0]
    while q[0] < 60:
        q[0] += 1
        nrc.set_servoJ_pos(socket_fd, q)
        time.sleep(0.01)

    time.sleep(5)
    nrc.close_servoJ(socket_fd)
    print("跟踪结束")

    nrc.disconnect_robot(socket_fd)
    print("已断开连接")

if __name__ == '__main__':
    main()
