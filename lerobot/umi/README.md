# UMI + Pi0.5 单手抓取任务训练与推理 Pipeline

本文档说明基于 Pika 采集器 + 天链机械臂的单手抓取任务完整流程，包括数据采集、同步、转换、训练和推理。目标任务：

```text
Take the item from the table and place it in the basket
```

模型使用 LeRobot 版本的 pi0.5，训练频率 30Hz，状态和动作统一使用 8 维末端位姿：

```text
xyz(3) + quat_xyzw(4) + gripper(1)
```

## 0. 整体流程

```text
ROS2 话题数据
  -> 原始 per-frame JSON + JPEG
  -> 时间同步 (sync.txt)
  -> HDF5 (data.hdf5)
  -> LeRobot dataset
  -> pi0.5 训练
  -> 推理部署 (ZMQ bridge)
```

各阶段脚本：

| 阶段 | 脚本绝对路径 |
|------|-------------|
| 采集 | `/home/user/lerobot/umi/datatools/capture_data.py` |
| 时间同步 | `/home/user/lerobot/umi/datatools/data_sync.py` |
| 打包 HDF5 | `/home/user/lerobot/umi/datatools/data_to_hdf5.py` |
| 转 LeRobot | `/home/user/lerobot/umi/pika_pickup/hdf5_to_parquet.py` |
| 推理服务 | `/home/user/lerobot/umi/policy_server.py` |
| 推理桥节点 | `/home/user/lerobot/umi/infer_bridge_node.py` |
| 一键启动推理 | `/home/user/lerobot/umi/start_infer.sh` |

## 1. 数据采集

脚本：`/home/user/lerobot/umi/datatools/capture_data.py`

配置：`/home/user/lerobot/umi/datatools/capture_config.yaml`

```yaml
topics:
  - name: /machineArm/eefPose
    type: geometry_msgs/msg/PoseStamped
    sub_path: arm/endPose/machineArmEffpose

  - name: /gripper/gripper/data
    type: data_msgs/msg/Gripper
    sub_path: gripper/encoder/pika

  - name: /camera/color/image_raw
    type: sensor_msgs/msg/Image
    sub_path: camera/color/pikaGripperDepthCamera

  - name: /camera_fisheye/color/image_raw
    type: sensor_msgs/msg/Image
    sub_path: camera/color/pikaGripperFisheyeCamera
```

每条消息按消息头时间戳命名为 `<sec>.<nanosec>.json` 或 `.jpg`，落盘到对应子目录。

采集命令：

```bash
python3 /home/user/lerobot/umi/datatools/capture_data.py \
  --dataset-dir /home/user/pika_data \
  --episode-index 0
```

按回车停止，数据保存在 `/home/user/pika_data/episode0/<sub_path>/`。

## 2. 时间同步

脚本：`/home/user/lerobot/umi/datatools/data_sync.py`

各传感器以文件名（时间戳）为时间轴，以帧数最少的流为参考，对其他流做 nearest-neighbor 匹配，超过 `--max-dt`（默认 0.1s）的帧丢弃。每个子目录写出 `sync.txt`，列出对齐后使用的文件名。

```bash
python3 /home/user/lerobot/umi/datatools/data_sync.py \
  --dataset-dir /home/user/pika_data \
  --episode-index 0 \
  --max-dt 0.1
```

## 3. 打包 HDF5

脚本：`/home/user/lerobot/umi/datatools/data_to_hdf5.py`

读取 `sync.txt` 对齐后的文件，将各路数据写入 `episode<N>/data.hdf5`：

| HDF5 键 | 内容 |
|---------|------|
| `eef_pose` | `(N, 7)` float32: [x, y, z, roll, pitch, yaw, gripper] |
| `cameraColor/pikaDepthCamera` | base64 编码 MP4 视频 |
| `cameraColor/pikaFisheyeCamera` | base64 编码 MP4 视频 |
| `language_instruction` | 任务文本字符串 |

末端位姿格式为 7D：前 6 维是 xyz + RPY（弧度），第 7 维是夹爪开合角度。

```bash
python3 /home/user/lerobot/umi/datatools/data_to_hdf5.py \
  --datasetDir /home/user/pika_data \
  --episodeIndex 0 \
  --language_instruction "Take the item from the table and place it in the basket"
```

## 4. 转换为 LeRobot 数据集

脚本：`/home/user/lerobot/umi/pika_pickup/hdf5_to_parquet.py`（绝对式）或 `/home/user/lerobot/umi/pika_pickup/hdf5_to_parquet_v2.py`（增量式）

### 4.1 State 和 Action 定义

**State (8D)**：相对于 episode 第 0 帧的绝对位姿

```text
[平移(3), 旋转四元数 xyzw(4), 夹爪绝对值(1)]
```

计算方式（以 t0 帧为基准坐标系）：

```python
T_t0_inv = np.linalg.inv(get_transform_matrix(eef_pose[0]))
T_rel    = T_t0_inv @ get_transform_matrix(eef_pose[i])
state    = [T_rel[:3,3], R.from_matrix(T_rel[:3,:3]).as_quat(), gripper]
```

**Action (8D)**：当前帧到 future 帧的 SE(3) 相对增量

```text
[平移增量(3), 旋转四元数增量 xyzw(4), future 帧夹爪绝对值(1)]
```

```python
T_delta  = np.linalg.inv(T_curr) @ T_future
action   = [T_delta[:3,3], R.from_matrix(T_delta[:3,:3]).as_quat(), gripper_future]
```

四元数均强制 `qw >= 0` 保证半球唯一性。

### 4.2 相机处理

两路相机从 HDF5 的 base64 MP4 中解码，resize 到 224×224（INTER_AREA），转 RGB 后写入 LeRobot video feature：

| LeRobot 特征键 | 来源 | 分辨率 |
|--------------|------|--------|
| `observation.images.pika_depth_l` | pikaDepthCamera | 224×224 |
| `observation.images.pika_fish_l` | pikaFisheyeCamera | 224×224 |

### 4.3 转换命令

绝对式 state + action：

```bash
conda run --no-capture-output -n hdf5tolerobot \
  python3 /home/user/lerobot/umi/pika_pickup/hdf5_to_parquet.py
```

增量式 action：

```bash
conda run --no-capture-output -n hdf5tolerobot \
  python3 /home/user/lerobot/umi/pika_pickup/hdf5_to_parquet_v2.py
```

输出目录：`/home/user/lerobot/umi/pika_pickup/lerobot_data`

## 5. 训练

### 5.1 微调命令

```bash
conda activate lerobot
unset http_proxy https_proxy all_proxy ALL_PROXY
HF_ENDPOINT=https://hf-mirror.com lerobot-train \
  --dataset.repo_id=lerobot_data682 \
  --dataset.root=/home/user/lerobot/umi/pika_pickup/lerobot_data \
  --policy.type=pi05 \
  --policy.pretrained_path=lerobot/pi05_base \
  --output_dir=/home/user/lerobot/outputs/pi05_finetune_expert_data682 \
  --job_name=pi05_so101_expert_data682 \
  --batch_size=8 \
  --policy.train_expert_only=true \
  --policy.use_amp=true \
  --policy.gradient_checkpointing=true \
  --wandb.enable=false \
  --policy.push_to_hub=false \
  --policy.repo_id=local/pi05_so101_dummy_data682 \
  --steps=50000 \
  --save_freq=5000 \
  --log_freq=100
```

checkpoint 输出目录：`/home/user/lerobot/outputs/pi05_finetune_expert_data682/checkpoints/`

### 5.2 继续训练命令

```bash
conda activate lerobot
HF_HUB_OFFLINE=1 lerobot-train \
  --config_path=/home/user/lerobot/outputs/015000/pretrained_model/train_config.json \
  --resume=false \
  --policy.pretrained_path=/home/user/lerobot/outputs/015000/pretrained_model \
  --output_dir=/home/user/lerobot/outputs/pi05_finetune_new_lr \
  --optimizer.lr=1e-05 \
  --scheduler.decay_lr=1e-06 \
  --dataset.repo_id=local/lerobot_data610 \
  --dataset.root=/home/user/lerobot/umi/pika_pickup/lerobot_data_no_center
```

## 6. 推理部署

推理采用双进程架构，解决 ROS 2（Python 3.10）与 LeRobot（Python 3.12）的环境冲突：

```text
ROS2 侧 (Python 3.10)                        模型侧 (Python 3.12, conda lerobot)
/home/user/lerobot/umi/infer_bridge_node.py  <── ZMQ REQ/REP ──>  /home/user/lerobot/umi/policy_server.py
  订阅相机 + 状态话题                                                  加载 pi0.5 + 预/后处理器
  resize 224×224                                                      predict_action_chunk
  发布 /arm_trajectory                                                postprocessor 反归一化
```

ZMQ 通信地址：`tcp://127.0.0.1:5555`

### 6.1 一键启动

```bash
bash /home/user/lerobot/umi/start_infer.sh
```

按顺序启动 6 个 gnome-terminal 窗口：

| 顺序 | 节点 | 脚本 | 环境 | 延迟 |
|------|------|------|------|------|
| 1 | 夹爪相机与夹爪 | `/home/user/lerobot/umi/pika_ros/scripts/start_single_gripper.bash` | 系统 Python | 立即 |
| 2 | 控制节点 | `/home/user/lerobot/umi/22.07/TCB_SDK/example/tianchain_arm_control_node.py` | conda control | +3s |
| 3 | 夹爪节点 | `/home/user/lerobot/umi/pika_ros/scripts/ctrl_gripper.py` | 系统 Python | +6s |
| 4 | 视觉节点 | `/home/user/lerobot/umi/pika_ros/scripts/get_realtime_data_ros2_V2.py` | 系统 Python | +10s |
| 5 | 推理服务 | `/home/user/lerobot/umi/policy_server.py` | conda lerobot | +5s |
| 6 | 推理桥节点 | `/home/user/lerobot/umi/infer_bridge_node.py` | 系统 Python | +40s |

### 6.2 手动逐节点启动

```bash
# 1. 夹爪相机与夹爪
cd /home/user/lerobot/umi/pika_ros/scripts/
conda deactivate
bash start_single_gripper.bash

# 2. 控制节点
conda run --no-capture-output -n control \
  python3 /home/user/lerobot/umi/22.07/TCB_SDK/example/tianchain_arm_control_node.py

# 3. 夹爪节点
conda deactivate
source /opt/ros/humble/setup.bash
source /home/user/lerobot/umi/pika_ros/install/setup.bash
/usr/bin/python3 /home/user/lerobot/umi/pika_ros/scripts/ctrl_gripper.py

# 4. 视觉节点
/usr/bin/python3 /home/user/lerobot/umi/pika_ros/scripts/get_realtime_data_ros2_V2.py

# 5. 推理服务（加载模型，需稍等）
unset http_proxy https_proxy all_proxy ALL_PROXY HTTP_PROXY HTTPS_PROXY
conda run --no-capture-output -n lerobot \
  python3 /home/user/lerobot/umi/policy_server.py

# 6. 推理桥节点（等其他节点就绪后启动）
/usr/bin/python3 /home/user/lerobot/umi/infer_bridge_node.py
```

### 6.3 其他常用命令

```bash
# 回归原点
conda run --no-capture-output -n control \
  python3 /home/user/lerobot/umi/22.07/TCB_SDK/example/go_home.py

# 复现轨迹
source /opt/ros/humble/setup.bash
python3 /home/user/lerobot/umi/replay_episode.py \
  --episode /home/user/lerobot/umi/22.07/TCB_SDK/example/data.hdf5
```

## 7. umidata 数据集说明

`/home/user/umidata/` 下有三个原始 HDF5 数据集，各自对应不同的采集批次和转换脚本。

### 7.1 pickup_0612

```text
路径：/home/user/umidata/pickup_0612/
规模：212 个 episode
说明：第一批采集数据（单次采集）
```

该目录下的转换脚本均位于 `/home/user/lerobot/umi/pickup_0612/`，输出目录在数据集根目录下：

| 脚本 | 频率 | Action 定义 | 输出目录 |
|------|------|------------|---------|
| `hdf5_to_parquet_v5.py` | 30Hz (stride=1) | 相邻帧 SE(3) 增量 | `/home/user/umidata/pickup_0612/lerobot_data_stride5_30hz_relative_action` |
| `hdf5_to_parquet_15hz.py` | 15Hz (stride=2) | 相隔 2 帧 SE(3) 增量 | `/home/user/umidata/pickup_0612/lerobot_data_15hz_relative_action` |
| `hdf5_to_parquet_v6.py` | 30Hz (stride=1) | 预存 20 步 chunk，shape=(20,8) | `/home/user/umidata/pickup_0612/lerobot_data_chunk20` |

转换命令（以 15Hz 版本为例）：

```bash
conda run --no-capture-output -n hdf5tolerobot \
  python3 /home/user/lerobot/umi/pickup_0612/hdf5_to_parquet_15hz.py
# 脚本内配置：
# fold_path = '/home/user/umidata/pickup_0612'
# repo_id   = 'lerobot_data_15hz_relative_action'
```

### 7.2 pickup_0612_all

```text
路径：/home/user/umidata/pickup_0612_all/
规模：424 个 episode（= pickup_0612 的 212 个 + 第二批 212 个）
说明：两次采集合并，注意两批次相机深度键名有差异：
  ep0-199:   cameraDepth key = gray_pikaDepthCamera
  ep200+:    cameraDepth keys = gray_pikaDepthCamera_l / _r
  cameraColor 键名两批一致，无需分支处理
```

转换脚本位于数据集目录内：

| 脚本 | 频率 | Action 定义 | 输出目录 |
|------|------|------------|---------|
| `/home/user/umidata/pickup_0612_all/hdf5_to_lerobot_pickup_all.py` | 15Hz (stride=2) | 相隔 2 帧 SE(3) 增量，含质量过滤 + 四阶段状态机 | `/home/user/umidata/pickup_0612_all/lerobot_data_pickup_all_15hz` |
| `/home/user/umidata/pickup_0612_all/hdf5_to_parquet_15hz.py` | 15Hz (stride=2) | 相隔 2 帧 SE(3) 增量（无状态机） | `/home/user/umidata/pickup_0612_all/lerobot_data_pickup_all_15hz` |

`hdf5_to_lerobot_pickup_all.py` 相比简单版本额外包含：
- 帧数过少、位置/旋转/夹爪跳变检测，自动排除异常 episode
- 夹爪四阶段状态机（靠近 → 夹取 → 运输 → 放置），夹取和运输阶段施加 `GRIP_SQUEEZE` 调整

转换命令：

```bash
conda run --no-capture-output -n hdf5tolerobot \
  python3 /home/user/umidata/pickup_0612_all/hdf5_to_lerobot_pickup_all.py
# 脚本内配置：
# ROOT_DIR = '/home/user/umidata/pickup_0612_all'
# REPO_ID  = 'lerobot_data_pickup_all_15hz'
```

### 7.3 pika_pickup

```text
路径：/home/user/umidata/pika_pickup/
规模：212 个 episode
说明：与 pickup_0612 为同一批数据，但转换脚本版本更多，
      是各种 State/Action 定义实验的主要数据集
```

转换脚本位于数据集目录内，各版本定义演进如下：

| 脚本 | State 定义 | Action 定义 | 输出目录 |
|------|-----------|------------|---------|
| `/home/user/umidata/pika_pickup/hdf5_to_parquet.py` | 相对 t0 绝对位姿 8D | 相对 t0 绝对位姿 8D（绝对式） | `/home/user/umidata/pika_pickup/lerobot_data` |
| `/home/user/umidata/pika_pickup/hdf5_to_parquet_v2.py` | 相对 t0 绝对位姿 8D | 相邻帧 SE(3) 增量 8D（增量式） | `/home/user/umidata/pika_pickup/lerobot_data_delta` |
| `/home/user/umidata/pika_pickup/hdf5_to_parquet_v4.py` | 相对 t0 平移 + 当前帧绝对旋转四元数 8D | 相邻帧 SE(3) 增量 8D | `/home/user/umidata/pika_pickup/lerobot_data_abs_quat` |
| `/home/user/umidata/pika_pickup/hdf5_to_parquet_v5.py` | 相对 t0 绝对位姿 8D | 相隔 5 帧 SE(3) 增量 8D (stride=5) | `/home/user/umidata/pika_pickup/lerobot_data_stride5` |

目前训练使用的数据集为 `lerobot_data`（绝对式），对应命令（来自 `使用命令` 文件）：

```bash
# 绝对式
conda run --no-capture-output -n hdf5tolerobot \
  python3 /home/user/lerobot/umi/pika_pickup/hdf5_to_parquet.py

# 增量式
conda run --no-capture-output -n hdf5tolerobot \
  python3 /home/user/lerobot/umi/pika_pickup/hdf5_to_parquet_v2.py
```

### 7.4 各数据集汇总

| 数据集目录 | episode 数 | 当前可用 LeRobot 子目录 | 主要用途 |
|-----------|-----------|----------------------|---------|
| `/home/user/umidata/pickup_0612` | 212 | `lerobot_data_15hz_relative_action`（训练用） | 第一批单次采集 |
| `/home/user/umidata/pickup_0612_all` | 424 | `lerobot_data_pickup_all_15hz` | 两批合并，数据量翻倍 |
| `/home/user/umidata/pika_pickup` | 212 | `lerobot_data`（训练用） | State/Action 定义实验 |

## 9. 目录结构

```text
/home/user/lerobot/umi/
├── 使用命令                                        # 各节点启动命令速查
├── start_infer.sh                                  # 一键启动推理（6 个终端窗口）
├── policy_server.py                                # 推理服务 (conda lerobot, ZMQ REP)
├── infer_bridge_node.py                            # 推理桥 (ROS2 Python 3.10, ZMQ REQ)
├── replay_episode.py                               # 轨迹复现工具
├── offline_visualize.py                            # 离线数据可视化
├── datatools/
│   ├── capture_config.yaml                         # ROS2 话题订阅配置
│   ├── capture_data.py                             # 采集：订阅话题 → per-frame JSON/JPEG
│   ├── data_sync.py                                # 时间同步 → sync.txt
│   ├── data_to_hdf5.py                             # 打包 → data.hdf5
│   └── data_process.py                             # HDF5 统计分析工具
├── pika_pickup/
│   ├── hdf5_to_parquet.py                          # HDF5 → LeRobot dataset（绝对式）
│   ├── hdf5_to_parquet_v2.py                       # HDF5 → LeRobot dataset（增量式）
│   └── lerobot_data/                               # 转换输出的 LeRobot 数据集
├── pika_ros/                                       # Pika 设备驱动与 ROS2 节点
│   └── scripts/
│       ├── start_single_gripper.bash               # 单夹爪启动脚本
│       ├── ctrl_gripper.py                         # 夹爪控制节点
│       └── get_realtime_data_ros2_V2.py            # 视觉节点
└── 22.07/TCB_SDK/
    └── example/
        ├── tianchain_arm_control_node.py           # 天链机械臂控制节点
        └── go_home.py                              # 回归原点脚本

/home/user/lerobot/outputs/                         # 训练 checkpoint 输出根目录
/home/user/pika_data/                               # 原始采集数据根目录
```
