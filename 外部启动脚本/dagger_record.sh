#!/bin/bash
set -euo pipefail
mkdir -p /home/user/pika_logs/dagger
log_path="/home/user/pika_logs/dagger/run-$(date +%Y%m%d-%H%M%S).log"
exec > >(tee "$log_path") 2>&1
echo "本次终端日志：$log_path"
case " $* " in
    *' --keyboard '*|*' --help '*|*' --sensor-test '*) ;;
    *) echo '读取脚踏需要 sudo 验证；模型和机械臂程序仍以普通用户运行。'; sudo -v ;;
esac
set +u
source /opt/ros/humble/setup.bash
source /home/user/lerobot/umi/pika_ros/install/setup.bash
set -u
export RMW_IMPLEMENTATION="${RMW_IMPLEMENTATION:-rmw_cyclonedds_cpp}"
echo "ROS 传输：$RMW_IMPLEMENTATION"
exec /home/user/miniconda3/envs/control/bin/python -u /home/user/lerobot/umi/dagger/record.py "$@"
