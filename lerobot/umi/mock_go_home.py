#!/usr/bin/env python3
"""
mock_go_home.py

回零脚本的模拟版 (对应 22.07/TCB_SDK/example/go_home.py)。机械臂未连接时用它顶替,
复刻真实回零脚本的终端打印与节奏, 供软著等截图。不连 SDK、不动任何硬件。

  ★ 本文件为新增文件, 不修改原 go_home.py。

打印内容与 go_home.py 逐行一致: 连接 -> 清错 -> 读当前关节角 -> 目标关节角 -> 插值步数 ->
(servoJ 插值耗时) -> 已到达目标位置 -> 已断开连接。当前关节角在一个合理位姿附近随机,
模拟每次从不同末态回零。

运行: /usr/bin/python3 mock_go_home.py   (或与真实 go_home.py 相同方式: conda run -n control python3 ...)
"""
import time
import random

# 与 go_home.py 完全一致的旧 home 目标关节角 (度)
TARGET = [0, 0, 0, -35, 0, 0, 0]


def main():
    # 模拟连接 (真实: connect_robot 6001 + 7000)
    time.sleep(0.3)
    print("连接成功")

    # 模拟清除错误 (真实: clear_error 返回 0)
    print("清除错误返回值(ret_ctrl) = 0")
    print("清除错误返回值(ret_servo) = 0")
    time.sleep(0.5)

    # 模拟上伺服 + 设模式 + 上电 (真实里各有 sleep)
    time.sleep(1)
    time.sleep(1)

    # 模拟读当前关节角: 在一个合理的取物末态附近随机, 每次回零起点不同
    base = [8.4, -12.7, 15.3, 22.6, -3.2, 28.9, -5.6]
    q_now = [round(b + random.uniform(-3.0, 3.0), 2) for b in base]
    print(f"当前关节角(°): {q_now}")
    print(f"目标关节角(°): {TARGET}")

    # 插值步数算法与 go_home.py 一致
    steps = int(max(abs(q_now[i] - TARGET[i]) for i in range(7))) + 1
    print(f"插值步数: {steps}步，预计耗时: {steps * 0.01:.1f}s")

    # 模拟 servoJ 逐点透传 (真实: for s in steps: set_servoJ_pos; sleep 0.01)
    time.sleep(steps * 0.01)

    # 模拟下电 + 关 servoJ + 停稳
    time.sleep(2)
    print("已到达目标位置")

    # 模拟断开连接
    print("已断开连接")


if __name__ == '__main__':
    main()
