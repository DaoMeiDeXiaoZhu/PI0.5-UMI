#!/usr/bin/env python3
import rclpy
from rclpy.node import Node

from data_msgs.msg import Gripper
from std_msgs.msg import Float32

def map_strings_to_indices(string_list):
    return {string: index for index, string in enumerate(string_list)}

class GripperController(Node):
    def __init__(self,gipper_list):
        super().__init__('gripper_ctrl_node')
        
        self.gipper_list = gipper_list
        self.gipper_dic = map_strings_to_indices(gipper_list)
        self.gipper_data_list = [None] * len(gipper_list)

        self.publisher_ = self.create_publisher(Gripper, '/gripper/gripper/ctrl', 100)
        self.create_subscription(Float32, '/hardware/gripper/ctrl', self._gripper_cmd_callback, 10)

        self.distance  = 0.1  # 夹爪距离 (米)
        self.enable = True
        
        self.timer = self.create_timer(0.05, self.timer_callback)
        self.get_logger().info('夹爪控制节点已启动，正在发送数据...')

    def timer_callback(self):
        msg = Gripper()
        

        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'gripper_link'

        msg.angle = 0.0         # 电机角度 (弧度)
        msg.distance = self.distance      # 夹爪距离 (米)
        msg.effort = 0.0        # 扭矩/力
        msg.velocity = 0.0      # 速度
        msg.enable = self.enable       # 使能开关 (设为 True 夹爪才会运动)
        msg.set_zero = False    
        
        self.publisher_.publish(msg)
        self.get_logger().info(f'进入控制回调了，控制数据为{self.distance}')
        # self.get_logger().info(f'已发布 -> 角度: {msg.angle}, 距离: {msg.distance}, 使能: {msg.enable}')

    def _gripper_cmd_callback(self, msg: Float32):
        self.set_girpper_distance(float(msg.data))
        # self.get_logger().info(f'进入回调了，正在发送数据...发送数据为{msg.data}')

    def set_girpper_distance(self,distance, enable=True):
        # self.get_logger().info(f'进入gripper回调了，接收数据为{distance}')
        self.distance = distance
        self.enable = enable


def gripper_control(node):
    # rclpy.init()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info('检测到 Ctrl+C，节点正在关闭...')
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    rclpy.init()
    gripper_list = ['/gripper/gripper/ctrl']
    node = GripperController(gripper_list)
    # 部署：纯粹 spin 节点，夹爪距离完全由 /hardware/gripper_cmd 订阅驱动。
    # (原先此处的 set_girpper_distance 测试循环会覆盖真实指令且 enable=False，已删除)
    gripper_control(node)