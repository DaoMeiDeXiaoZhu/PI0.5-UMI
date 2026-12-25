#!/usr/bin/env python3
# 只读状态查询：不发送任何运动/上电/清错指令
import sys
SDK = "/home/user/lerobot/umi/22.07/TCB_SDK/example/天链机器人-机械臂SDK(Python)/Python/Linux/x86/2403_SDK_x86"
sys.path.insert(0, SDK)
import nrc_interface as nrc

fd = nrc.connect_robot("192.0.2.13", "6001")
if fd <= 0:
    print(f"连接失败 fd={fd}"); sys.exit(2)
print("控制通道连接成功")

def rd(label, fn, n=1):
    try:
        b = nrc.VectorInt(n)
        ret = fn(fd, b)
        print(f"{label}: ret={ret} value={[b[i] for i in range(n)]}")
    except Exception as e:
        print(f"{label}: 异常 {e}")

rd("伺服状态(0停止/1就绪/2错误/3运行)", nrc.get_servo_state)
rd("当前模式", nrc.get_current_mode)
rd("运行状态", nrc.get_robot_running_state)

try:
    p = nrc.VectorDouble(7)
    ret = nrc.get_current_position(fd, 0, p)
    print(f"当前关节角: ret={ret} q={[round(p[i],3) for i in range(7)]}")
except Exception as e:
    print("当前关节角: 异常", e)

nrc.disconnect_robot(fd)
