#!/bin/bash
# 最小夹爪启动 + 开合测试（不启相机 / 机械臂 / 推理）
#
# 对应 start_infer.sh 里的夹爪两段逻辑:
#   窗口1 → start_single_gripper.bash → open_single_gripper.launch.py
#            其中真正驱动夹爪的是 serial_gripper_imu (串口 /dev/ttyUSB60)
#   窗口3 → ctrl_gripper.py
#            订阅 /hardware/gripper_cmd(Float32) → 发布 /gripper/ctrl(Gripper)
#            serial_gripper_imu 再订阅 /gripper/ctrl 写电机
#
# 本脚本只拉起 serial_gripper_imu + ctrl_gripper，然后跑一遍开合序列。
#
# 用法:
#   bash start_gripper_test.sh              # 自动开合测试
#   bash start_gripper_test.sh --interactive
#   bash start_gripper_test.sh --val 0.04

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PIKA_SCRIPTS="$SCRIPT_DIR/pika_ros/scripts"
SERIAL_PORT="/dev/ttyUSB60"
TEST_ARGS=("$@")

cleanup() {
  echo ""
  echo "=== 清理后台节点 ==="
  [[ -n "${HW_PID:-}" ]] && kill "$HW_PID" 2>/dev/null || true
  [[ -n "${CTRL_PID:-}" ]] && kill "$CTRL_PID" 2>/dev/null || true
  wait 2>/dev/null || true
}
trap cleanup EXIT INT TERM

echo "=== 1/3 串口权限 & udev symlink → $SERIAL_PORT ==="
# 与 start_single_gripper.bash 一致: CH340(1a86:7522) → /dev/ttyUSB60
# isGripper 仅在 ttyUSB60/61 时为 true，必须用这个 symlink
if [[ ! -e "$SERIAL_PORT" ]]; then
  sudo sh -c 'echo "KERNEL==\"ttyUSB*\", ATTRS{idVendor}==\"1a86\", ATTRS{idProduct}==\"7522\", MODE:=\"0777\", SYMLINK+=\"ttyUSB60\"" > /etc/udev/rules.d/gripper_serial.rules'
  sudo udevadm control --reload-rules
  sudo udevadm trigger
  sleep 1
fi
sudo chmod a+rw /dev/ttyUSB* 2>/dev/null || true

if [[ ! -e "$SERIAL_PORT" ]]; then
  echo "错误: 找不到 $SERIAL_PORT，请确认夹爪 USB 已插入 (CH340 1a86:7522)"
  ls -l /dev/ttyUSB* 2>/dev/null || echo "(无 ttyUSB 设备)"
  exit 1
fi
echo "串口就绪: $(readlink -f "$SERIAL_PORT" 2>/dev/null || echo "$SERIAL_PORT")"

echo "=== 2/3 启动 serial_gripper_imu（仅夹爪驱动，无相机）==="
source /opt/ros/humble/setup.bash
source "$SCRIPT_DIR/pika_ros/install/setup.bash"

ros2 run sensor_tools serial_gripper_imu --ros-args \
  -r __node:=serial_gripper_imu \
  -p serial_port:="$SERIAL_PORT" \
  -p joint_name:=center_joint \
  -p motor_current_limit:=1000.0 \
  -p motor_current_redundancy:=500.0 \
  -p mit_mode:=true \
  -p ctrl_rate:=50.0 \
  -r /gripper/ctrl:=/gripper/ctrl \
  -r /gripper/data:=/gripper/data \
  -r /gripper/joint_state:=/gripper/joint_state &
HW_PID=$!
sleep 2

if ! kill -0 "$HW_PID" 2>/dev/null; then
  echo "错误: serial_gripper_imu 启动失败"
  exit 1
fi
echo "serial_gripper_imu pid=$HW_PID"

echo "=== 3/3 启动 ctrl_gripper.py ==="
/usr/bin/python3 "$PIKA_SCRIPTS/ctrl_gripper.py" &
CTRL_PID=$!
sleep 1

if ! kill -0 "$CTRL_PID" 2>/dev/null; then
  echo "错误: ctrl_gripper.py 启动失败"
  exit 1
fi
echo "ctrl_gripper.py pid=$CTRL_PID"

echo "=== 运行开合测试: test_gripper.py ${TEST_ARGS[*]:-(auto)} ==="
# 默认走 /hardware/gripper_cmd → ctrl_gripper → /gripper/ctrl → 硬件
/usr/bin/python3 "$PIKA_SCRIPTS/test_gripper.py" "${TEST_ARGS[@]}"

echo "测试结束。Ctrl+C 或脚本退出后会自动关掉硬件/控制节点。"
