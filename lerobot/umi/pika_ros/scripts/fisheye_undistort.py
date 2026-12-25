# -*- coding: utf-8 -*-
import rospy
import cv2
import numpy as np
from sensor_msgs.msg import Image
from cv_bridge import CvBridge, CvBridgeError

# ── 标定参数 ────────────────────────────────────────────────────────────────────
K = np.array([[201.89752656,   0.,         305.20820896],
              [  0.,         201.78242147, 239.99741893],
              [  0.,           0.,           1.        ]])
D = np.array([[-0.02888546, 0.01593145, -0.00734619, 0.00067358]])

IMAGE_SIZE   = (640, 480)    # 相机输入分辨率 (width, height)
OUT_SIZE     = IMAGE_SIZE
OUTPUT_FOCAL = 200           # 调大视野变窄边缘拉伸少，调小视野变宽边缘拉伸多
CAMERA_TOPIC = "/camera_fisheye_l/color/image_raw"


class FisheyeUndistorter:
    def __init__(self):
        self.bridge = CvBridge()

        ow, oh = OUT_SIZE
        K_new = np.array([[OUTPUT_FOCAL, 0.,           ow / 2],
                          [0.,           OUTPUT_FOCAL, oh / 2],
                          [0.,           0.,           1.    ]])
        self.map1, self.map2 = cv2.fisheye.initUndistortRectifyMap(
            K, D, np.eye(3), K_new, (ow, oh), cv2.CV_16SC2
        )

        self.sub = rospy.Subscriber(
            CAMERA_TOPIC, Image, self._callback, queue_size=1, buff_size=2**24
        )
        print(f"[undistort] Subscribing to {CAMERA_TOPIC}")
        print("[undistort] Press q to quit.")

    def _callback(self, msg):
        try:
            frame = self.bridge.imgmsg_to_cv2(msg, "bgr8")
        except CvBridgeError as e:
            rospy.logerr(e)
            return

        undist = cv2.remap(frame, self.map1, self.map2, cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_CONSTANT, borderValue=0)

        combined = np.hstack([frame, undist])
        cv2.putText(combined, "Original",    (10, 28),          cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,210,0), 2)
        cv2.putText(combined, "Undistorted", (frame.shape[1]+10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,210,0), 2)
        cv2.imshow("Fisheye undistort  [q=quit]", combined)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            rospy.signal_shutdown("quit")
            cv2.destroyAllWindows()


if __name__ == "__main__":
    rospy.init_node("fisheye_undistorter", anonymous=True)
    FisheyeUndistorter()
    rospy.spin()
