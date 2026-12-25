
#/bin/bash

sudo sh -c 'echo "ACTION==\"add\", KERNELS==\"1-8.4:1.0\", SUBSYSTEMS==\"usb\", MODE:=\"0777\", SYMLINK+=\"ttyUSB50\"" > /etc/udev/rules.d/sensor_serial.rules'
sudo sh -c 'echo "ACTION==\"add\", KERNELS==\"1-6.4:1.0\", SUBSYSTEMS==\"usb\", MODE:=\"0777\", SYMLINK+=\"ttyUSB60\"" > /etc/udev/rules.d/gripper_serial.rules'

sudo sh -c 'echo "ACTION==\"add\", KERNEL==\"video*\", KERNELS==\"1-8.1:1.0\", SUBSYSTEMS==\"usb\", ENV{ID_V4L_CAPABILITIES}==\"*:capture:*\", MODE:=\"0777\", SYMLINK+=\"video50\"" > /etc/udev/rules.d/sensor_fisheye.rules'
sudo sh -c 'echo "ACTION==\"add\", KERNEL==\"video*\", KERNELS==\"1-6.1:1.0\", SUBSYSTEMS==\"usb\", ENV{ID_V4L_CAPABILITIES}==\"*:capture:*\", MODE:=\"0777\", SYMLINK+=\"video60\"" > /etc/udev/rules.d/gripper_fisheye.rules'

sudo udevadm control --reload-rules && sudo service udev restart && sudo udevadm trigger
            