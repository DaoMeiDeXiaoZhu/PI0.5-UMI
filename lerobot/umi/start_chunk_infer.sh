#!/bin/bash
# 一键启动推理所有节点（单夹爪模式 · Chunk 令牌传递推理）
# 启动顺序：硬件节点 → 视觉节点 → 推理服务 → 推理桥
# 说明：policy_server_chunk 每次请求同步跑一次完整推理，返回整段 action_chunk；
#       infer_bridge_node_chunk 以令牌传递方式一次性发布整段动作，等 arm 节点执行完
#       发回 /chunk_done 才解锁下一次推理；arm 节点批量做 IK 后顺序执行整段 chunk。

CONDA_INIT="source /home/user/miniconda3/etc/profile.d/conda.sh"

echo "正在启动推理系统（Chunk 模式），共 6 个节点..."

# 1. 夹爪相机与夹爪（立即启动）
gnome-terminal --title="1-夹爪相机" -- bash -c "
  echo '=== 启动夹爪相机与夹爪 ==='
  $CONDA_INIT && conda deactivate
  cd ~/lerobot/umi/pika_ros/scripts/
  bash start_single_gripper.bash
  exec bash
"

# 2. 控制节点（3s 后启动）
gnome-terminal --title="2-控制节点" -- bash -c "
  echo '=== 等待 3s 后启动控制节点 ==='
  sleep 3
  conda run --no-capture-output -n control \
    python3 /home/user/lerobot/umi/22.07/TCB_SDK/example/tianchain_arm_control_node_chunk.py
  exec bash
"

# 3. 夹爪节点（6s 后启动，需要相机 ROS topic 就绪）
gnome-terminal --title="3-夹爪节点" -- bash -c "
  echo '=== 等待 6s 后启动夹爪节点 ==='
  sleep 6
  $CONDA_INIT && conda deactivate
  source /opt/ros/humble/setup.bash
  source /home/user/lerobot/umi/pika_ros/install/setup.bash
  /usr/bin/python3 /home/user/lerobot/umi/pika_ros/scripts/ctrl_gripper.py
  exec bash
"

# 4. 视觉节点（10s 后启动）
gnome-terminal --title="4-视觉节点" -- bash -c "
  echo '=== 等待 10s 后启动视觉节点 ==='
  sleep 10
  /usr/bin/python3 /home/user/lerobot/umi/pika_ros/scripts/get_realtime_data_ros2_V2.py
  exec bash
"

# 5. 推理服务（5s 后启动，早点启动让模型加载）
gnome-terminal --title="5-推理服务" -- bash -c "
  echo '=== 等待 5s 后启动推理服务（加载模型中...）==='
  sleep 5
  unset http_proxy https_proxy all_proxy ALL_PROXY HTTP_PROXY HTTPS_PROXY
  conda run --no-capture-output -n lerobot \
    python3 /home/user/lerobot/umi/policy_server_chunk.py
  exec bash
"

# 6. 推理桥节点（40s 后启动，等待模型加载与其他节点就绪；令牌传递 + /chunk_done 握手）
gnome-terminal --title="6-推理桥节点" -- bash -c "
  echo '=== 等待 40s 后启动推理桥节点（Chunk 令牌传递）==='
  sleep 40
  /usr/bin/python3 /home/user/lerobot/umi/infer_bridge_node_chunk.py
  exec bash
"

echo "6 个窗口已全部发起启动。推理桥节点将在 40s 后自动启动。"
