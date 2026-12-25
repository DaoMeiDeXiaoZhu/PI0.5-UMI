#!/bin/bash
# Auto-generated device binding configuration file
# Generated at: 2026-06-30 16:42:22

# Clear existing rule files
sudo sh -c 'echo "" > /etc/udev/rules.d/serial.rules'
sudo sh -c 'echo "" > /etc/udev/rules.d/fisheye.rules'

# Serial device binding rules
sudo sh -c 'echo "ACTION==\"add\", KERNELS==\"1-4.4:1.0\", SUBSYSTEMS==\"usb\", MODE:=\"0777\", SYMLINK+=\"ttyUSB81\"" >> /etc/udev/rules.d/serial.rules'
sudo sh -c 'echo "ACTION==\"add\", KERNELS==\"1-3.4:1.0\", SUBSYSTEMS==\"usb\", MODE:=\"0777\", SYMLINK+=\"ttyUSB82\"" >> /etc/udev/rules.d/serial.rules'

# Fisheye camera binding rules
sudo sh -c 'echo "ACTION==\"add\", KERNEL==\"video*[02468]\", KERNELS==\"1-4.1:1.0\", SUBSYSTEMS==\"usb\", MODE:=\"0777\", SYMLINK+=\"video81\"" >> /etc/udev/rules.d/fisheye.rules'
sudo sh -c 'echo "ACTION==\"add\", KERNEL==\"video*[02468]\", KERNELS==\"1-3.1:1.0\", SUBSYSTEMS==\"usb\", MODE:=\"0777\", SYMLINK+=\"video82\"" >> /etc/udev/rules.d/fisheye.rules'

# Reload rules and trigger
sudo udevadm control --reload-rules && sudo service udev restart && sudo udevadm trigger

echo "Device binding rules applied. Please reconnect devices for changes to take effect."
