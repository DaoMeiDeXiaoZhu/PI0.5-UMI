#!/bin/bash
set -e
# Reuse the PDF's sensor stack; disable direct gripper following for DAgger.
if [[ $# -ne 0 ]]; then
    echo '用法：bash ~/dagger_start.sh（检查数据用 bash ~/dagger_record.sh --check）' >&2
    exit 2
fi
bash /home/user/bind_pika.sh --check
for path in /dev/ttyUSB50 /dev/ttyUSB60 /dev/video60; do
    if [[ ! -r "$path" || ! -w "$path" ]]; then
        echo "设备未开放读写权限：$path。先停止旧传感器，在本机终端运行 bash ~/tele_start.sh --bind，再重试本命令。" >&2
        exit 1
    fi
done
if pgrep -f '[r]os2 launch.*(open_sensor_gripper|open_single_gripper|sensors.launch.py)' >/dev/null; then
    echo '旧传感器或 DAgger 传感器程序仍在运行，请先在对应终端 Ctrl+C 停止后重试。' >&2
    exit 1
fi
source /opt/ros/humble/setup.bash
source /home/user/lerobot/umi/pika_ros/install/setup.bash
export RMW_IMPLEMENTATION="${RMW_IMPLEMENTATION:-rmw_cyclonedds_cpp}"
echo "ROS 传输：$RMW_IMPLEMENTATION（采集终端需保持一致）"
# Replacement gripper D405: RealSense SDK serial from the 2026-10-27 driver log.
# USB descriptor serial 900000000001 is different; rs_launch needs the SDK serial.
# The other D405 (SDK serial 900000000002) is on USB 2-8.2.
gripper_depth_camera_no="${PIKA_GRIPPER_DEPTH_CAMERA_NO:-900000000003}"
echo "夹爪深度相机序列号：$gripper_depth_camera_no"
echo '启动 DAgger 传感器，保留本终端。不启动机械臂运动。'
exec ros2 launch /home/user/lerobot/umi/dagger/sensors.launch.py \
    gripper_depth_camera_no:="_$gripper_depth_camera_no" \
    sensor_serial_port:=/dev/ttyUSB50 gripper_serial_port:=/dev/ttyUSB60 \
    gripper_fisheye_port:=60 camera_fps:=30 camera_width:=640 camera_height:=480 \
    camera_profile:=640,480,30
