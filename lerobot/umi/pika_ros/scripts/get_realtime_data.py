# -*- coding: utf-8 -*-

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from geometry_msgs.msg import PoseStamped
from scipy.spatial.transform import Rotation as R
from data_msgs.msg import Gripper

from sensor_msgs.msg import Image
from cv_bridge import CvBridge, CvBridgeError
import cv2

class PoseInterface:
    def __init__(self, node, eef_topic_name="/pika_pose_l", gripper_topic_name="/gripper_l/data"):
        self.current_eefpose = None
        self.current_gripper = None
        self.current_joint = None

        self.prev_pose = None
        self.lastframe_eefpose = [0.0, 0.0, 0.0]

        # 使用传入的节点创建订阅器
        self.sub_eff = node.create_subscription(PoseStamped, eef_topic_name, self.effpose_callback, 10)
        self.sub_girpper = node.create_subscription(Gripper, gripper_topic_name, self.gripper_callback, 10)

    def effpose_callback(self, msg):
        self.current_eefpose = msg

        if self.prev_pose is None:
            self.prev_pose = msg.pose.position
            return
        
        self.lastframe_eefpose = [
            msg.pose.position.x - self.prev_pose.x,
            msg.pose.position.y - self.prev_pose.y,
            msg.pose.position.z - self.prev_pose.z
        ]
        self.prev_pose = msg.pose.position
        
    def gripper_callback(self, msg):
        self.current_gripper = msg

    def get_pose(self, data_typ=1):
        '''
        data_typ: 1返回欧拉角 0返回四元数
        '''
        if self.current_eefpose is None or self.current_gripper is None:
            return None
        
        p = self.current_eefpose.pose.position
        o = self.current_eefpose.pose.orientation
        g_angle = self.current_gripper.angle

        if data_typ == 1:
            quat = [o.x, o.y, o.z, o.w]
            r = R.from_quat(quat)
            r = r.as_euler('xyz', degrees=True)
            return [p.x, p.y, p.z, r[0], r[1], r[2], g_angle]
        return [p.x, p.y, p.z, o.x, o.y, o.z, o.w, g_angle]

    def get_delta_xyz(self):
        return self.lastframe_eefpose
    
class CameraInterface():
    def __init__(self, node, camer_topic):
        self.topic_name = camer_topic
        self.bridge = CvBridge()
        self.current_image = None
        node.create_subscription(Image, camer_topic, self._callback, 10)
    
    def _callback(self, data):
        try:
            cv_image = self.bridge.imgmsg_to_cv2(data, "bgr8")
            self.current_image = cv_image
        except CvBridgeError as e:
            print(f"CvBridge 转换错误: {e}")

    def get_image(self):
        return self.current_image
        
def main(args=None):
    rclpy.init(args=args)
    
    # 创建一个统一的管理节点
    node = Node('get_realtime_data_node')
    
    # 实例化接口，将 node 注入进去
    # pose_api = PoseInterface(node, "/pika_pose_l")
    # cam_center = CameraInterface(node, "/435_center_port/color/image_raw")
    cam_fisher = CameraInterface(node, "/camera_fisheye/color/image_raw")
    cam_color = CameraInterface(node, "/camera/aligned_depth_to_color/image_raw")
    
    # 创建 ROS 2 频率控制频率器（30 Hz）
    rate = node.create_rate(30)
    
    print("ROS 2 数据获取节点已启动...")

    try:
        while rclpy.ok():
            # 必须让 ROS 2 轮询处理一次回调，否则数据永远不会更新
            # rclpy.spin_once(node)

            # position = pose_api.get_pose()
            # delta = pose_api.get_delta_xyz()
            # # frame_center = cam_center.get_image()
            frame_fisher = cam_fisher.get_image()
            frame_color = cam_color.get_image()
            
            # if position:
            #     print("--- 当前机械臂数据 ---")
            #     print("当前位置: X={:.2f}, Y={:.2f}, Z={:.2f}".format(position[0], position[1], position[2]))
            #     print("当前姿态(欧拉角): {:.2f}, {:.2f}, {:.2f}".format(position[3], position[4], position[5]))
            #     print(f"当前夹爪角度: {position[6]}")
            #     if delta:
            #         print("末端xyz变化: x={:.2f} y={:.2f} z={:.2f}".format(delta[0], delta[1], delta[2]))
            # else:
            #     print("尚未获取到姿态/夹爪数据...")

            if frame_fisher is not None and frame_color is not None:
                    # cv2.imshow("Camera_center Real-time", frame_center)
                cv2.imshow("Camera_fisher Real-time", frame_fisher)
                cv2.imshow("Camera_color Real-time", frame_color)
                
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
            else:
                print("等待图像数据中...")
                
            rate.sleep()

    except KeyboardInterrupt:
        print("\n用户中断，正在退出...")
    finally:
        # 清理资源与优雅关闭
        cv2.destroyAllWindows()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

if __name__ == '__main__':
    main()