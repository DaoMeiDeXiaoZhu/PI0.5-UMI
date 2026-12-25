#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from functools import partial
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import threading
import queue
import cv2
import numpy as np
import time

def map_strings_to_indices(string_list):
    return {string: index for index, string in enumerate(string_list)}

# ── 鱼眼去畸变参数 (与 infer_bridge_node_undistort.py 保持一致) ──────────────
_FISHEYE_TOPIC = '/camera_fisheye/color/image_raw'

_K = np.array([[201.89752656,   0.,         305.20820896],
               [  0.,         201.78242147, 239.99741893],
               [  0.,           0.,           1.        ]])
_D = np.array([[-0.02888546, 0.01593145, -0.00734619, 0.00067358]])
_IMAGE_SIZE   = (640, 480)
_OUTPUT_FOCAL = 200

def _build_undistort_maps():
    ow, oh = _IMAGE_SIZE
    K_new = np.array([[_OUTPUT_FOCAL, 0.,           ow / 2],
                      [0.,           _OUTPUT_FOCAL, oh / 2],
                      [0.,           0.,            1.    ]])
    map1, map2 = cv2.fisheye.initUndistortRectifyMap(
        _K, _D, np.eye(3), K_new, (ow, oh), cv2.CV_16SC2
    )
    return map1, map2

_UNDISTORT_MAP1, _UNDISTORT_MAP2 = _build_undistort_maps()


class ImageProcessorNode(Node):
    def __init__(self, camera_list):
        super().__init__('image_processor_node')
        self.bridge = CvBridge()

        self.camera_list = camera_list
        self.camera_dic = map_strings_to_indices(camera_list)
        self.camera_data_list = [None] * len(camera_list)

        self.subs = []
        for camera_name in self.camera_list:
            self.subs.append(self.create_subscription(
                Image,
                camera_name,
                partial(self.image_callback, camera_id=self.camera_dic[camera_name],
                        topic=camera_name),
                qos_profile_sensor_data
            ))

    def image_callback(self, msg, camera_id, topic):
        try:
            cv_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
            # if topic == _FISHEYE_TOPIC:
            #     cv_image = cv2.remap(
            #         cv_image, _UNDISTORT_MAP1, _UNDISTORT_MAP2,
            #         cv2.INTER_LINEAR,
            #         borderMode=cv2.BORDER_CONSTANT,
            #         borderValue=0,
            #     )
            cv_image = cv2.resize(cv_image, (224, 224), interpolation=cv2.INTER_AREA)
            self.camera_data_list[camera_id] = cv_image
        except Exception as e:
            self.get_logger().error(f"转换失败: {e}")

    # def _processing_worker(self):
    #     while rclpy.ok():
    #         try:
    #             frame = self.image_queue.get(timeout=1.0)
                
    #             my_awesome_processing_pipeline(frame)
                
    #             self.image_queue.task_done()
    #         except queue.Empty:
    #             continue
    
    def get_image(self, camera_name):
        if camera_name in self.camera_dic:
            return self.camera_data_list[self.camera_dic[camera_name]]
        else:
            return None
        
def ros_data_process(node):
    # rclpy.init()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    rclpy.init()
    camera_list = ['/camera_fisheye/color/image_raw',"/camera/color/image_raw",'/camera_center/color/image_raw']
    # camera_list = ['/camera_center/color/image_raw']  
    # camera_list = ['/camera_fisheye/color/image_raw',"/camera/color/image_raw"]
    node = ImageProcessorNode(camera_list)
    ros_thread = threading.Thread(target=ros_data_process, args=(node,), daemon=True)
    ros_thread.start()
    while True:
        for camera in camera_list:
            camera_data = node.get_image(camera)
            if camera_data is not None:
                # print("enter")
                cv2.imshow(f"Processed Result {camera}", camera_data)
        cv2.waitKey(1)
