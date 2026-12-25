# PI0.5-UMI

**单臂桌面抓取与收纳** · UMI / PIKA 示教采集 · π₀.₅ 微调 · RTC 真机推理

桌面上有多件物品，机械臂需要找到目标、闭合夹爪，再将物品放入篮子。下方视频展示了这一过程。点击画面可查看完整演示。

[![单臂从桌面抓取物品，右侧为收纳篮](media/preview.jpg)](media/PI0.5-UMI.mp4)

[观看演示 · 1 分 12 秒 · 720p](media/PI0.5-UMI.mp4) · [下载视频](https://github.com/DaoMeiDeXiaoZhu/PI0.5-UMI/raw/refs/heads/main/media/PI0.5-UMI.mp4) · [双臂织物折叠项目](https://github.com/DaoMeiDeXiaoZhu/PI0.5-TLArm)

## 任务与数据

基础指令为 “Take the item from the table and place it in the basket”。[任务文件](lerobot/umi/task_instruction.json) 还给出了指定抓取零食并避开干扰物的例子。

| 阶段 | 实现 | 入口 |
| --- | --- | --- |
| 采集 | 记录 PIKA 相机、位姿和夹爪数据，按时间同步并生成 HDF5 | [ROS 2 工作区](lerobot/umi/pika_ros/) · [采集工具](lerobot/umi/datatools/) |
| 转换 | 将示教轨迹转换为 LeRobot 数据集，处理夹爪开合信号 | [15 Hz 遥操转换](lerobot/umi/tele_pickup/hdf5_to_parquet_tele.py) |
| 微调 | 使用 LeRobot 训练 π₀.₅ 策略 | [模型实现](lerobot/src/lerobot/policies/pi05/) · [实验配置](configs/exp4/) |
| 推理 | 策略服务异步生成动作，推理桥通过 ZMQ 获取动作并发布控制目标 | [策略服务](lerobot/umi/policy_server.py) · [推理桥](lerobot/umi/infer_bridge_node.py) |
| 人工纠正 | 记录人工接管片段，审核并导出纠正数据 | [DAgger](lerobot/umi/dagger/README_zh.md) · [操作脚本](外部启动脚本/) |

### 如何理解 8 维动作

[模型配置](configs/exp4/config.json) 包含两路 224 × 224 图像、8 维状态和 8 维动作。两路图像分别来自深度相机的彩色通道和鱼眼相机。以仓库的 15 Hz 遥操转换脚本为例，原始数据按 30 Hz 记录，每隔一帧取样。

- **状态**为相对本条轨迹起点的末端位置、四元数和夹爪开度。
- **动作**为当前末端坐标系下的位置增量、旋转增量和目标夹爪开度。四元数顺序为 `x, y, z, w`。
- **关节回放**使用 7 个关节角和夹爪值。即使同为 8 维，也不能把策略的末端动作直接发送给关节回放接口。

## 环境准备

目标环境为 Linux、ROS 2 Humble 和支持 CUDA 的训练设备。控制与策略推理使用独立环境，原机包版本见 [env](env/)。请在 Python 3.12 或更高版本的策略环境中安装本仓库的 LeRobot。

```bash
git clone https://github.com/DaoMeiDeXiaoZhu/PI0.5-UMI.git
cd PI0.5-UMI
python -m pip install -e ./lerobot
lerobot-train --help
```

使用硬件前，按设备安装 PIKA、RealSense、天链 SDK 和 TRAC-IK 的兼容依赖。原机 ROS 构建产物已移除，在安装 ROS 依赖后重新构建。

```bash
cd lerobot/umi/pika_ros
source /opt/ros/humble/setup.bash
colcon build --symlink-install
source install/setup.bash
```

原脚本使用 `/home/user/lerobot`、`~/lerobot` 等路径，请改为克隆目录中的 `lerobot`。设备地址和序列号已用示例值替换，需配置本机 IP、USB 绑定和相机序列号。使用可选的语言指令生成工具时，通过环境变量 `DASHSCOPE_API_KEY` 提供密钥。

## 从采集到推理

### 1. 录制并转换

先核对 [采集配置](lerobot/umi/datatools/capture_config.yaml) 中的话题，检查两路画面、位姿和夹爪时间戳。使用 [TL_record.sh](lerobot/umi/datatools/TL_record.sh) 或 [遥操录制脚本](外部启动脚本/record_teleop.sh) 录一条短轨迹，再检查同步结果。

> **转换脚本会删除已有的输出目录。** 运行前将 `DATA_ROOT` 指向原始数据，将 `OUTPUT_DIR` 设为全新的独立目录，并按自己的数据重新设置 `BLACKLIST`。原脚本中的排除编号仅适用于当时的数据集。

### 2. 训练

以下命令从项目根目录执行。先准备完整的 LeRobot 数据集、可访问的基础模型和相应分词器，替换示例路径。20 步用于检查加载与训练流程。

```bash
lerobot-train \
  --dataset.repo_id=lerobot_tele_15hz \
  --dataset.root=/path/to/lerobot_tele_15hz \
  --policy.type=pi05 \
  --policy.pretrained_path=lerobot/pi05_base \
  --policy.train_expert_only=true \
  --policy.gradient_checkpointing=true \
  --policy.push_to_hub=false \
  --policy.repo_id=local/pi05_umi \
  --output_dir=outputs/pi05_umi_smoke \
  --batch_size=1 --steps=20 --wandb.enable=false
```

更多单卡和多卡参数见 [训练命令](lerobot/umi/训练，推理脚本/训练命令.md)。此示例用于说明训练入口，未验证它能复现 exp4 的完整训练过程。

### 3. 真机部署

1. 在策略服务中设置 `CHECKPOINT`、`LOCAL_TOKENIZER` 和数据集路径。检查点需包含匹配的模型权重、预处理器、反归一化参数和统计量。
2. 核对 [控制节点](lerobot/umi/22.07/TCB_SDK/example/tianchain_arm_control_node.py) 默认使用的 TCB710_06N 机器人描述与实际设备是否一致。确认基座、末端坐标系、夹爪范围及关节限位。
3. 阅读 [启动脚本](lerobot/umi/start_infer.sh) 的六个进程及环境设置。该脚本会连接硬件，启动后机械臂可能运动。先做离线检查，确认急停可用、工作区无人且无其他进程控制机械臂后，再低速验证。

仓库保留源码、配置和演示视频。原始示教数据、模型权重、分词器、预编译动态库、日志及实验备份未发布。当前版本未在全新 GPU 环境或实体机械臂上完成端到端验证。第三方组件的许可见相应子目录。

可选的 RealSense 外观模型包（realsense2_description）未随仓库分发。如使用相机模型可视化或依赖该包的 ROS 启动文件，请单独安装对应 ROS 2 版本。
