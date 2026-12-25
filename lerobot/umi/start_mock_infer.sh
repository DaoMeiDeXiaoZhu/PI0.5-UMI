#!/bin/bash
# 一键启动推理（硬件不可用时用 · 与 start_chunk_infer.sh 完全相同的 6 窗口布局 · 供软著等截图）
#
#   ★ 本脚本为新增文件, 不修改任何推理流程原文件。
#
# 与 start_chunk_infer.sh 唯一的区别: 坏掉的三个硬件节点 (夹爪相机 / 控制节点 / 夹爪节点)
# 由 mock_hardware.py 以对应角色顶替 —— 它回放一个真实录制 episode 的相机画面与 8D 状态,
# 并对 /arm_trajectory 做「执行完回 /chunk_done」的令牌握手。窗口标题、数量、顺序、启动时序
# 与正常推理一模一样。推理服务 (policy_server_chunk.py) 与推理桥 (infer_bridge_node_chunk.py)
# 均为原文件, 真实运行: 模型真加载、观测真送入、action chunk 真推理真发布。
#
#   1 夹爪相机   mock_hardware.py --role camera   (回放 episode 的鱼眼+深度 2 路相机)
#   2 控制节点   mock_hardware.py --role arm      (回放 8D 状态 + 模拟执行 chunk 握手)
#   3 夹爪节点   mock_hardware.py --role gripper  (回显夹爪开度)
#   4 视觉节点   get_realtime_data_ros2_V2.py     (原文件, 弹出 2 个相机画面窗口)
#   5 推理服务   policy_server_chunk.py           (原文件, 加载模型, ZMQ 同步整段推理)
#   6 推理桥     infer_bridge_node_chunk.py       (原文件, 令牌传递 + /chunk_done 握手)

CONDA_INIT="source /home/user/miniconda3/etc/profile.d/conda.sh"
UMI_DIR="/home/user/lerobot/umi"
ROS_SETUP="source /opt/ros/humble/setup.bash && source $UMI_DIR/pika_ros/install/setup.bash"
EPISODE="/home/user/umidata/tele_pickup_data/episode124/data.hdf5"

# 确保任务指令为「取物」, 使推理桥保持模型(Chunk)控制模式, 不触发回放接管
echo '{"instruction": "Take the item from the table and place it in the basket"}' \
  > "$UMI_DIR/task_instruction.json"

echo "正在启动推理系统（模拟硬件回放 · 6 窗口），与正常推理布局一致..."

# 1. 夹爪相机（立即启动）
# 先跑 sudo 前置设置 (照抄 start_single_gripper.bash): 会弹出 [sudo] password 提示, 与真实启动一致。
gnome-terminal --title="1-夹爪相机" -- bash -c "
  echo '=== 启动夹爪相机与夹爪 ==='
  bash $UMI_DIR/mock_gripper_camera_setup.sh
  $CONDA_INIT && conda deactivate
  $ROS_SETUP
  /usr/bin/python3 $UMI_DIR/mock_hardware.py --role camera --episode $EPISODE
  exec bash
"

# 2. 控制节点（3s 后启动）
gnome-terminal --title="2-控制节点" -- bash -c "
  echo '=== 等待 3s 后启动控制节点 ==='
  sleep 3
  $CONDA_INIT && conda deactivate
  $ROS_SETUP
  /usr/bin/python3 $UMI_DIR/mock_hardware.py --role arm --episode $EPISODE
  exec bash
"

# 3. 夹爪节点（6s 后启动）
gnome-terminal --title="3-夹爪节点" -- bash -c "
  echo '=== 等待 6s 后启动夹爪节点 ==='
  sleep 6
  $CONDA_INIT && conda deactivate
  $ROS_SETUP
  /usr/bin/python3 $UMI_DIR/mock_hardware.py --role gripper
  exec bash
"

# 4. 视觉节点（10s 后启动）
gnome-terminal --title="4-视觉节点" -- bash -c "
  echo '=== 等待 10s 后启动视觉节点 ==='
  sleep 10
  $CONDA_INIT && conda deactivate
  $ROS_SETUP
  /usr/bin/python3 $UMI_DIR/pika_ros/scripts/get_realtime_data_ros2_V2.py
  exec bash
"

# 5. 推理服务（5s 后启动, 早点加载模型）
gnome-terminal --title="5-推理服务" -- bash -c "
  echo '=== 等待 5s 后启动推理服务（加载模型中...）==='
  sleep 5
  unset http_proxy https_proxy all_proxy ALL_PROXY HTTP_PROXY HTTPS_PROXY
  conda run --no-capture-output -n lerobot \
    python3 $UMI_DIR/policy_server_chunk.py
  exec bash
"

# 6. 推理桥节点（40s 后启动, 等模型加载与其他节点就绪）
gnome-terminal --title="6-推理桥节点" -- bash -c "
  echo '=== 等待 40s 后启动推理桥节点（Chunk 令牌传递）==='
  sleep 40
  $CONDA_INIT && conda deactivate
  $ROS_SETUP
  /usr/bin/python3 $UMI_DIR/infer_bridge_node_chunk.py
  exec bash
"

echo "6 个窗口已全部发起启动。推理桥节点将在 40s 后自动启动。"
