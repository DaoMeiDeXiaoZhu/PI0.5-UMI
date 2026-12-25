#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import threading
import queue
import cv2
import time

def my_awesome_processing_pipeline(image_raw):
    """
    """
    time.sleep(0.02) 
    # gray = cv2.cvtColor(image_raw, cv2.COLOR_BGR2GRAY)
    cv2.imshow("Processed Result", image_raw)
    cv2.waitKey(1)

class ImageProcessorNode(Node):
    def __init__(self):
        super().__init__('image_processor_node')
        self.bridge = CvBridge()
        
        self.image_queue = queue.Queue(maxsize=1)
        
        self.sub = self.create_subscription(
            Image,
            '/camera/color/image_raw',
            self.image_callback,
            qos_profile_sensor_data
        )
        
        self.worker_thread = threading.Thread(target=self._processing_worker, daemon=True)
        self.worker_thread.start()
        self.get_logger().info("数据处理流水线已启动...")

    def image_callback(self, msg):
        try:
            cv_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
            try:
                self.image_queue.put_nowait(cv_image)
            except queue.Full:
                pass
                
        except Exception as e:
            self.get_logger().error(f"转换失败: {e}")

    def _processing_worker(self):
        while rclpy.ok():
            try:
                frame = self.image_queue.get(timeout=1.0)
                
                my_awesome_processing_pipeline(frame)
                
                self.image_queue.task_done()
            except queue.Empty:
                continue

def main(args=None):
    rclpy.init(args=args)
    node = ImageProcessorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()