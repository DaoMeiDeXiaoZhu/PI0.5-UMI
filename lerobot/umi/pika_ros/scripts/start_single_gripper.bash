SCRIPT_DIR=$(dirname "$(readlink -f "$0")")
camera_fps=30
camera_width=640
camera_height=480
#depth_camera_no=900000000008
depth_camera_no=900000000005
#depth_camera_no=900000000014
#center_port=900000000009
sudo sh -c 'echo "KERNEL==\"ttyUSB*\", ATTRS{idVendor}==\"1a86\", ATTRS{idProduct}==\"7522\", MODE:=\"0777\", SYMLINK+=\"ttyUSB60\"" > /etc/udev/rules.d/gripper_serial.rules'
sudo sh -c 'echo "KERNEL==\"video*\", ATTRS{idVendor}==\"1bcf\", ATTRS{idProduct}==\"2cd1\", MODE:=\"0777\", SYMLINK+=\"video60\"" > /etc/udev/rules.d/gripper_fisheye.rules'
#sudo sh -c 'echo "KERNEL==\"video*\", ATTRS{idVendor}==\"1d6b\", ATTRS{idProduct}==\"0003\", MODE:=\"0777\", SYMLINK+=\"video70\"" > /etc/udev/rules.d/gripper_center_camera.rules'
sudo udevadm control --reload-rules && sudo service udev restart && sudo udevadm trigger

sudo chmod a+rw /dev/ttyUSB*
sudo chmod a+rw /dev/video*

source /opt/ros/humble/setup.bash && cd $SCRIPT_DIR/../install/sensor_tools/share/sensor_tools/scripts/ && chmod 777 usb_camera.py
#source $SCRIPT_DIR/../install/setup.bash && ros2 launch sensor_tools open_single_gripper.launch.py serial_port:=/dev/ttyUSB60 fisheye_port:=60 depth_camera_no:=_$depth_camera_no center_port:=_$center_port camera_fps:=$camera_fps camera_width:=$camera_width camera_height:=$camera_height camera_profile:=$camera_width,$camera_height,$camera_fps joint_name:=center_joint
source $SCRIPT_DIR/../install/setup.bash && ros2 launch sensor_tools open_single_gripper.launch.py serial_port:=/dev/ttyUSB60 fisheye_port:=60 depth_camera_no:=_$depth_camera_no camera_fps:=$camera_fps camera_width:=$camera_width camera_height:=$camera_height camera_profile:=$camera_width,$camera_height,$camera_fps joint_name:=center_joint

