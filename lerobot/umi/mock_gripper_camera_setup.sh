#!/bin/bash
# 夹爪相机的 sudo 前置设置 —— 照抄 start_single_gripper.bash 开头的设置部分 (不含 ros2 launch)。
#   ★ 新增文件, 不修改任何原文件。用途: 让 mock 的窗口1 与真实启动一样先弹 [sudo] password 提示,
#     并做真实的 udev 规则写入/reload。设备 chmod 的缺设备告警重定向掉, 保持截图干净。
sudo sh -c 'echo "KERNEL==\"ttyUSB*\", ATTRS{idVendor}==\"1a86\", ATTRS{idProduct}==\"7522\", MODE:=\"0777\", SYMLINK+=\"ttyUSB60\"" > /etc/udev/rules.d/gripper_serial.rules'
sudo sh -c 'echo "KERNEL==\"video*\", ATTRS{idVendor}==\"1bcf\", ATTRS{idProduct}==\"2cd1\", MODE:=\"0777\", SYMLINK+=\"video60\"" > /etc/udev/rules.d/gripper_fisheye.rules'
sudo udevadm control --reload-rules && sudo service udev restart && sudo udevadm trigger
sudo chmod a+rw /dev/ttyUSB* 2>/dev/null
sudo chmod a+rw /dev/video*  2>/dev/null
