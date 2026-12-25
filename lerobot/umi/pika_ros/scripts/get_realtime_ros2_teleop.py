#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.executors import MultiThreadedExecutor
from functools import partial
from sensor_msgs.msg import Image
from geometry_msgs.msg import PoseStamped
from data_msgs.msg import Gripper
from scipy.spatial.transform import Rotation as R
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from cv_bridge import CvBridge
import threading
import queue
import cv2
import time

class PoseInterfaceNode(Node):
    def __init__(self, eef_topic_name="/pika_pose", gripper_topic_name="/sensor/gripper/data"):
        super().__init__('pose_interface_node')
        
        self.current_eefpose = None
        self.current_gripper = None
        self.prev_pose_pos = None
        self.lastframe_delta_xyz = [0.0, 0.0, 0.0]

        self.sub_eff = self.create_subscription(
            PoseStamped, 
            eef_topic_name, 
            self.effpose_callback, 
            qos_profile_sensor_data 
        )
        
        self.sub_gripper = self.create_subscription(
            Gripper,
            gripper_topic_name, 
            self.gripper_callback, 
            qos_profile_sensor_data
        )

        self.get_logger().info(f"PoseInterfaceNode 已启动，监听: {eef_topic_name} 和 {gripper_topic_name}")

    def effpose_callback(self, msg):
        """末端执行器位姿回调"""
        self.current_eefpose = msg

        # 计算与上一帧的位移增量 (Delta XYZ)
        if self.prev_pose_pos is not None:
            self.lastframe_delta_xyz = [
                msg.pose.position.x - self.prev_pose_pos.x,
                msg.pose.position.y - self.prev_pose_pos.y,
                msg.pose.position.z - self.prev_pose_pos.z
            ]
        
        # 更新上一帧位置
        self.prev_pose_pos = msg.pose.position
        
    def gripper_callback(self, msg):
        """夹爪状态回调"""
        self.current_gripper = msg

    def get_pose(self, data_typ=1):
        """
        获取当前位姿数据
        data_typ: 1 返回 [x, y, z, roll, pitch, yaw, gripper] (角度)
                 0 返回 [x, y, z, qx, qy, qz, qw, gripper]
        """
        if self.current_eefpose is None or self.current_gripper is None:
        # if self.current_eefpose is None:
            self.get_logger().warn("尚未收到完整的位姿或夹爪数据", throttle_duration_sec=2.0)
            return None
        
        p = self.current_eefpose.pose.position
        o = self.current_eefpose.pose.orientation
        # if self.current_gripper is None:
        #     g_angle = 0.0
        # else:
        g_angle = self.current_gripper.angle

        if data_typ == 1:
            # 四元数转欧拉角 (xyz 顺序，度)
            quat = [o.x, o.y, o.z, o.w]
            r = R.from_quat(quat)
            euler = r.as_euler('xyz', degrees=True)
            return [p.x, p.y, p.z, euler[0], euler[1], euler[2], g_angle]
        
        # 返回四元数格式
        return [p.x, p.y, p.z, o.x, o.y, o.z, o.w, g_angle]

    def get_delta_xyz(self):
        """获取最近一帧的 XYZ 位移增量"""
        return self.lastframe_delta_xyz

def map_strings_to_indices(string_list):
    return {string: index for index, string in enumerate(string_list)}

def my_awesome_processing_pipeline(image_raw):
    """
    """
    # time.sleep(0.02) 
    # gray = cv2.cvtColor(image_raw, cv2.COLOR_BGR2GRAY)
    cv2.imshow("Processed Result", image_raw)
    cv2.waitKey(1)

class ImageProcessorNode(Node):
    def __init__(self, camera_list):
        super().__init__('image_processor_node')
        self.bridge = CvBridge()
        
        # self.image_queue = queue.Queue(maxsize=1)

        self.camera_list = camera_list
        self.camera_dic = map_strings_to_indices(camera_list)
        self.camera_data_list = [None] * len(camera_list)
        qos_profile = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT, # 核心：改为最佳努力模式，不重传
            history=HistoryPolicy.KEEP_LAST,
            depth=1 # 只保留最后一帧，减少堆积
        )
        
        self.subs = []
        for camera_name in self.camera_list:
            self.subs.append(self.create_subscription(
                Image,
                camera_name,
                partial(self.image_callback, camera_id=self.camera_dic[camera_name]),
                qos_profile_sensor_data
            ))
        
        # self.worker_thread = threading.Thread(target=self._processing_worker, daemon=True)
        # self.worker_thread.start()
        # self.get_logger().info("数据处理流水线已启动...")

    def image_callback(self, msg, camera_id):
        try:
            cv_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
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

if __name__ == '__main__':
    rclpy.init()
    # camera_list = ['/camera_fisheye/color/image_raw',"/camera/color/image_raw",'/camera_center/color/image_raw']
    # camera_list = ['/camera_center/color/image_raw']  
    camera_list = ['/gripper/camera_fisheye/color/image_raw',"/gripper/camera/color/image_raw"]
    image_node = ImageProcessorNode(camera_list)
    # data_node = PoseInterfaceNode(eef_topic_name = "/pika_pose", gripper_topic_name="/gripper/gripper/data")

    executor = MultiThreadedExecutor()
    executor.add_node(image_node)
    # executor.add_node(data_node)

    spin_thread = threading.Thread(target=executor.spin, daemon=True)
    spin_thread.start()

    while True:
        # eff_data = data_node.get_pose(data_typ=0)
        # if eff_data is not None:
        #     print(eff_data)
        for camera in camera_list:
            camera_data = image_node.get_image(camera)
            if camera_data is not None:
                # print("enter")
                cv2.imshow(f"Processed Result {camera}", camera_data)
        cv2.waitKey(1)

