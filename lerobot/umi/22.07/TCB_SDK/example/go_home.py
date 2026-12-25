#!/usr/bin/env python3
import os
import sys
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
SDK_DIR = os.path.join(_HERE, "天链机器人-机械臂SDK(Python)/Python/Linux/x86/2403_SDK_x86")
sys.path.insert(0, SDK_DIR)
import nrc_interface as nrc

ROBOT_IP  = "192.0.2.13"

# 旧home（原始零点，未做UMI高度标定）
TARGET  = [0, 0, 0, -35, 0, 0, 0]  # 目标关节角（度）

# 方案1：只改J4，到达目标高度z=0.5515m，但姿态会漂移（pitch 55°→48.7543°，偏差6.2457°）
#TARGET  = [0, 0, 0, -41.2457, 0, 0, 0]  # 目标关节角（度）

# 方案2：联合改J2/J4/J6，到达目标高度z=0.5515m，且姿态与旧home完全一致（roll=0, pitch=55°, yaw=0）
#TARGET    = [0, -4.6915, 0, -42.3651, 0, 12.0566, 0]  # 目标关节角（度）

vmax = [30, 30, 30, 30, 30, 30, 30]
amax = [1500, 1500, 1500, 1500, 1500, 1500, 1500]
jmax = [25000, 25000, 25000, 25000, 25000, 25000, 25000]

# 回零角速度上限 (度/秒)：越小越慢。插值步数据此计算 (每步 10ms)。
# 原实现相当于 ~100°/s (每步 ~1°)；这里降到 20°/s，回零更平缓、更安全。需更慢就再调小。
HOME_SPEED_DEG_S = 20.0
SERVO_DT = 0.01   # servoJ 发送周期 (s)，与下面 time.sleep 一致

def main():
    fd_ctrl  = nrc.connect_robot(ROBOT_IP, "6001")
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

    nrc.set_servo_state(fd_ctrl, 1)
    time.sleep(1)
    nrc.set_current_mode(fd_ctrl, 2)
    nrc.set_speed(fd_ctrl, 30)
    nrc.set_servo_poweron(fd_ctrl)
    time.sleep(1)

    pos_buf = nrc.VectorDouble(7)
    ret = nrc.get_current_position(fd_ctrl, 0, pos_buf)
    if ret != 0:
        print(f"读取当前位置失败: ret={ret}")
        nrc.disconnect_robot(fd_servo)
        nrc.disconnect_robot(fd_ctrl)
        return
    q_now = [pos_buf[i] for i in range(7)]
    print(f"当前关节角(°): {[round(v, 2) for v in q_now]}")
    print(f"目标关节角(°): {TARGET}")

    max_travel = max(abs(q_now[i] - TARGET[i]) for i in range(7))
    steps = int(max_travel / (HOME_SPEED_DEG_S * SERVO_DT)) + 1
    print(f"插值步数: {steps}步，预计耗时: {steps * SERVO_DT:.1f}s (回零速度 {HOME_SPEED_DEG_S:.0f}°/s)")

    # input("\n按 Enter 开始回零...")

    nrc.open_servoJ(fd_servo, vmax, amax, jmax)
    for s in range(1, steps + 1):
        alpha = s / steps
        q = [q_now[i] + alpha * (TARGET[i] - q_now[i]) for i in range(7)]
        nrc.set_servoJ_pos(fd_servo, q)
        time.sleep(SERVO_DT)

    time.sleep(2)
    nrc.set_current_mode(fd_ctrl, 1)
    nrc.set_servo_poweroff(fd_ctrl)
    
    nrc.close_servoJ(fd_servo)
    print("已到达目标位置")
    # # ret=nrc.get_servo_state(fd_ctrl, pos_buf)
    # print(f"当前伺服状态: {ret}")

    nrc.disconnect_robot(fd_servo)
    nrc.disconnect_robot(fd_ctrl)
    
    print("已断开连接")

if __name__ == '__main__':
    main()
