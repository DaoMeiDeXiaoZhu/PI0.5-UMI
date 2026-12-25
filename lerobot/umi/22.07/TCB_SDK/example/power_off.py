#!/usr/bin/env python3
import os
import sys
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
SDK_DIR = os.path.join(_HERE, "天链机器人-机械臂SDK(Python)/Python/Linux/x86/2403_SDK_x86")
sys.path.insert(0, SDK_DIR)
import nrc_interface as nrc

ROBOT_IP = "192.0.2.13"

def main():
    fd_ctrl = nrc.connect_robot(ROBOT_IP, "6001")
    fd_servo = nrc.connect_robot(ROBOT_IP, "7000")
    if fd_ctrl <= 0 or fd_servo <= 0:
        print(f"连接失败: fd_ctrl={fd_ctrl}, fd_servo={fd_servo}")
        return
    print("连接成功")

    ret_ctrl = nrc.clear_error(fd_ctrl)
    ret_servo = nrc.clear_error(fd_servo)
    print(f"清除错误返回值(ret_ctrl) = {ret_ctrl}")
    print(f"清除错误返回值(ret_servo) = {ret_servo}")

    time.sleep(0.5)

    # 直接下电，不移动到零位
    nrc.set_current_mode(fd_ctrl, 1)
    nrc.set_servo_poweroff(fd_ctrl)
    nrc.close_servoJ(fd_servo)
    print("已下电（未回零）")

    nrc.disconnect_robot(fd_servo)
    nrc.disconnect_robot(fd_ctrl)
    print("已断开连接")

if __name__ == '__main__':
    main()
