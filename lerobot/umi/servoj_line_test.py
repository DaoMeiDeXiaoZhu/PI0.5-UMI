#!/usr/bin/env python3
"""
servoj_line_test.py

测试 servoJ 模式下末端走直线。
策略：在笛卡尔空间线性插值末端位置（姿态保持不变），
      预先批量求解所有 IK，再按 100Hz 流式发送。

运行前确认：
  - 机械臂处于安全姿态，运动方向无障碍物
  - MOVE_AXIS / MOVE_DISTANCE 根据实际情况修改
"""
import os
import sys
import time
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
SDK_DIR = os.path.join(_HERE, "天链机器人-机械臂SDK(Python)/Python/Linux/x86/2403_SDK_x86")
sys.path.insert(0, SDK_DIR)
import nrc_interface as nrc

from tracikpy import TracIKSolver

# ── 配置 ──────────────────────────────────────────────────────────────────────
ROBOT_IP   = "192.0.2.13"
CTRL_PORT  = "6001"
SERVO_PORT = "7000"

URDF_PATH = os.path.join(_HERE, "22.07/TCB_SDK/models/TCB710_06N_urdf/urdf/TCB710_06N_urdf.urdf")
BASE_LINK = "tl_robot_link0"
EEF_LINK  = "tl_robot_link_end"

SERVO_DT      = 0.1    # 发送周期 10ms = 100Hz
VMAX          = [300]  * 7
AMAX          = [3000] * 7
JMAX          = [50000]* 7

MOVE_AXIS     = 2       # 0=X  1=Y  2=Z
MOVE_DISTANCE = 0.03    # 单位：米，正负控制方向（此处 Z+ 向上 30mm）
MOVE_DURATION = 3.0     # 运动时长（秒）

# ── 辅助 ──────────────────────────────────────────────────────────────────────
def get_current_position(fd: int, coord: int = 0) -> list:
    """x86 SWIG SDK 需要传缓冲区，封装成返回列表。"""
    pos = nrc.VectorDouble(7)
    ret = nrc.get_current_position(fd, coord, pos)
    return [pos[i] for i in range(7)] if ret == 0 else []


def main():
    # ── 1. 加载 IK solver ────────────────────────────────────────────────────
    print(f"加载 URDF: {URDF_PATH}")
    ik = TracIKSolver(URDF_PATH, BASE_LINK, EEF_LINK, solve_type='Distance')

    # ── 2. 连接机械臂 ─────────────────────────────────────────────────────────
    fd_ctrl  = nrc.connect_robot(ROBOT_IP, CTRL_PORT)
    fd_servo = nrc.connect_robot(ROBOT_IP, SERVO_PORT)
    if fd_ctrl < 0 or fd_servo < 0:
        print(f"连接失败  fd_ctrl={fd_ctrl}  fd_servo={fd_servo}")
        return
    print("连接成功")

    # ── 3. 伺服上电 ───────────────────────────────────────────────────────────
    nrc.clear_error(fd_ctrl)
    time.sleep(0.3)
    nrc.set_servo_state(fd_ctrl, 1)
    time.sleep(0.5)
    nrc.set_current_mode(fd_ctrl, 2)
    nrc.set_servo_poweron(fd_ctrl)
    time.sleep(1.0)

    # ── 4. 读当前关节角，算 FK ────────────────────────────────────────────────
    q_deg = get_current_position(fd_ctrl, 0)
    if not q_deg:
        print("读取关节角失败")
        _shutdown(fd_ctrl, fd_servo)
        return

    q_start_rad = np.radians(q_deg[:7])
    T_start = ik.fk(q_start_rad)
    pos_start = T_start[:3, 3].copy()
    print(f"当前关节角 (°): {[round(v,2) for v in q_deg[:7]]}")
    print(f"末端位置   (m): {pos_start.round(4)}")

    # ── 5. 构造笛卡尔直线轨迹并批量求 IK ─────────────────────────────────────
    n_steps = int(MOVE_DURATION / SERVO_DT)
    delta = np.zeros(3)
    delta[MOVE_AXIS] = MOVE_DISTANCE
    axis_name = 'XYZ'[MOVE_AXIS]
    print(f"\n目标: 沿 {axis_name} 轴移动 {MOVE_DISTANCE*1000:+.0f} mm，"
          f"{MOVE_DURATION}s，{n_steps} 步")

    print("预计算 IK（全部求解完再运动）...")
    joint_traj = []
    q_seed = q_start_rad.copy()
    rng = np.random.default_rng(42)

    for i in range(n_steps):
        alpha = (i + 1) / n_steps
        T_tgt = T_start.copy()
        T_tgt[:3, 3] = pos_start + alpha * delta

        q_next = ik.ik(T_tgt, q_seed)

        if q_next is None:
            for _ in range(30):
                noise = rng.uniform(-0.05, 0.05, 7)
                q_next = ik.ik(T_tgt, q_seed + noise)
                if q_next is not None:
                    break

        if q_next is None:
            print(f"IK 第 {i} 步求解失败，中止")
            _shutdown(fd_ctrl, fd_servo)
            return

        joint_traj.append(q_next)
        q_seed = q_next

    # 打印首尾关节角变化
    q_end_deg = np.degrees(joint_traj[-1])
    print(f"末端关节角 (°): {[round(v,2) for v in q_end_deg]}")
    max_delta = np.max(np.abs(q_end_deg - np.array(q_deg[:7])))
    print(f"最大关节变化量: {max_delta:.2f}°")
    print("IK 预计算完成 ✓")

    # ── 6. 执行 ───────────────────────────────────────────────────────────────
    input("\n按 Enter 开始运动（Ctrl+C 可随时中断）...")

    nrc.open_servoJ(fd_servo, VMAX, AMAX, JMAX)
    print("运动中...")
    t0 = time.time()
    try:
        for i, q in enumerate(joint_traj):
            nrc.set_servoJ_pos(fd_servo, q.tolist())
            next_t = t0 + (i + 1) * SERVO_DT
            sleep_t = next_t - time.time()
            if sleep_t > 0:
                time.sleep(sleep_t)
    except KeyboardInterrupt:
        print("\n用户中断")

    nrc.close_servoJ(fd_servo)
    elapsed = time.time() - t0
    print(f"完成，实际耗时 {elapsed:.2f}s（预期 {MOVE_DURATION}s）")

    _shutdown(fd_ctrl, fd_servo)


def _shutdown(fd_ctrl, fd_servo):
    try:
        nrc.set_servo_poweroff(fd_ctrl)
    except Exception:
        pass
    nrc.disconnect_robot(fd_ctrl)
    nrc.disconnect_robot(fd_servo)
    print("已断开连接")


if __name__ == '__main__':
    main()
