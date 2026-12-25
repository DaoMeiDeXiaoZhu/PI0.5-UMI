#!/bin/bash
# Read-only host diagnostics. Never opens a camera or robot command connection.
set -u
mkdir -p /home/user/pika_data/dagger
diag_log="/home/user/pika_data/dagger/camera-diag-$(date +%Y%m%d-%H%M%S).log"
exec > >(tee "$diag_log") 2>&1
echo "诊断日志：$diag_log"
echo '只读检查；请保持现有传感器终端运行。'
date -Is
echo '【相机和传感器进程】'
pgrep -af 'realsense|usb_camera.py|ros2 launch|dagger/record.py' || true
echo '【视频设备映射】'
ls -l /dev/video* /dev/v4l/by-id/ 2>/dev/null || true
echo '【视频设备占用】'
if command -v fuser >/dev/null; then
    fuser -v /dev/video* 2>&1 || true
fi
echo '【USB拓扑】'
if command -v lsusb >/dev/null; then
    lsusb -t
fi
echo '【ROS环境和UDP缓冲上限】'
for diag_var in RMW_IMPLEMENTATION ROS_DOMAIN_ID ROS_LOCALHOST_ONLY; do
    echo "$diag_var=${!diag_var-未设置}"
done
sysctl net.core.rmem_max net.core.rmem_default net.core.wmem_max net.ipv4.ipfrag_time net.ipv4.ipfrag_high_thresh 2>&1 || true
echo '【UDP接收错误累计值】'
grep -E '^Udp:|^Ip:' /proc/net/snmp 2>/dev/null || true
echo '【近10分钟USB和视频内核事件】'
if command -v journalctl >/dev/null; then
    journalctl -k --since '10 minutes ago' --no-pager 2>&1 | grep -Ei 'usb|uvc|video|xhci|reset|disconnect|bandwidth|permission|权限|No journal|No entries|not seeing' | tail -100 || true
fi
echo '【ROS图像话题端点】'
set +u
source /opt/ros/humble/setup.bash
source /home/user/lerobot/umi/pika_ros/install/setup.bash
set -u
timeout 10 ros2 topic info /gripper/camera/color/image_raw -v || true
timeout 10 ros2 topic info /gripper/camera_fisheye/color/image_raw -v || true
echo "完成，日志：$diag_log"
