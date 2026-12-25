#!/usr/bin/env python3
"""
dump_inference_frames.py  (运行于系统 Python 3.10 + ROS 2 Humble)

用途: 抓取"推理时模型实际看到的画面"，供你目视核对是否符合预期 (相机没接反、颜色没错、
没有意外去畸变、resize 没有把主体裁掉)。

  ★ 本文件为新增文件, 不修改任何推理流程原文件。

预处理逐字照抄 infer_bridge_node_chunk.py / infer_bridge_node.py 的 image_cb:
  cv_image = self.bridge.imgmsg_to_cv2(msg, "rgb8")
  cv_image = cv2.resize(cv_image, (TARGET_W, TARGET_H), interpolation=cv2.INTER_AREA)
这两行处理完的画面就是 obs["images"][...] 里送进 policy_server 的内容 (RGB, 224x224, uint8)。

本工具只是"另开一个订阅者"独立复现同样的处理，不侵入 bridge，不影响正在跑的推理。

⚠️ 局限: 这只能验证"实时管线预处理有没有明显问题"(相机对应关系/颜色通道/裁剪范围)，
   不能验证"是否与训练时的转换脚本逐像素一致" —— 训练数据集在训练服务器 (/data3)，
   这台机器访问不到，这一点需要你在训练机上核实转换脚本的颜色/resize/去畸变约定。

运行: /usr/bin/python3 dump_inference_frames.py [--every 3] [--outdir <dir>]
  --every  N: 每 N 秒存一次快照 (默认 3s)
  --outdir   : 快照保存目录 (默认 ~/lerobot/umi/frame_dumps)
按 Ctrl+C 停止。
"""
import os
import time
import argparse

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge

# 与 infer_bridge_node_chunk.py / infer_bridge_node.py 的 CAMERA_MAPPING 逐字一致
CAMERA_MAPPING = {
    '/camera_fisheye/color/image_raw': 'observation.images.pika_fish_l',
    '/camera/color/image_raw':         'observation.images.pika_depth_l',
}
TARGET_W, TARGET_H = 224, 224


class FrameDumpNode(Node):
    def __init__(self, outdir, every_s):
        super().__init__('dump_inference_frames')
        self.bridge = CvBridge()
        self.outdir = outdir
        self.every_s = every_s
        os.makedirs(outdir, exist_ok=True)

        self.latest = {v: None for v in CAMERA_MAPPING.values()}
        self.raw_shape = {v: None for v in CAMERA_MAPPING.values()}
        for topic, feature_key in CAMERA_MAPPING.items():
            self.create_subscription(
                Image, topic,
                lambda msg, k=feature_key, t=topic: self._cb(msg, k, t),
                10,
            )
        self.create_timer(self.every_s, self._dump)
        self._n = 0
        self.get_logger().info(f"开始抓取 (与 bridge 预处理逐字一致), 每 {every_s}s 存一次 -> {outdir}")

    def _cb(self, msg: Image, feature_key: str, topic: str):
        try:
            # ↓↓↓ 与 infer_bridge_node_chunk.py image_cb 完全相同的两行 ↓↓↓
            cv_image = self.bridge.imgmsg_to_cv2(msg, "rgb8")
            self.raw_shape[feature_key] = cv_image.shape
            cv_image = cv2.resize(cv_image, (TARGET_W, TARGET_H), interpolation=cv2.INTER_AREA)
            # ↑↑↑ 送进模型前的最终画面 (RGB, 224x224, uint8) ↑↑↑
            self.latest[feature_key] = cv_image
        except Exception as e:
            self.get_logger().error(f"图像转换失败 ({feature_key}): {e}")

    def _dump(self):
        if any(v is None for v in self.latest.values()):
            missing = [k for k, v in self.latest.items() if v is None]
            self.get_logger().warn(f"还没收到画面: {missing}")
            return
        self._n += 1
        ts = time.strftime('%H%M%S')
        panels = []
        for key, img_rgb in self.latest.items():
            mean = img_rgb.reshape(-1, 3).mean(axis=0).round(1)
            self.get_logger().info(
                f"[{key}] 原始尺寸={self.raw_shape[key]} -> resize后={img_rgb.shape} "
                f"RGB均值={tuple(mean)}"
            )
            # 存单独文件 (cv2.imwrite 要 BGR, 这里的 img_rgb 是 RGB, 需转一下再存)
            bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
            short = key.split('.')[-1]
            fn = os.path.join(self.outdir, f"{ts}_{short}.png")
            cv2.imwrite(fn, bgr)
            # 放大到 336x336 方便看清楚, 加文字标注, 拼成对照图
            big = cv2.resize(bgr, (336, 336), interpolation=cv2.INTER_NEAREST)
            cv2.putText(big, short, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            panels.append(big)
        combined = np.hstack(panels)
        combo_fn = os.path.join(self.outdir, f"{ts}_side_by_side.png")
        cv2.imwrite(combo_fn, combined)
        self.get_logger().info(f"已存快照 #{self._n}: {combo_fn}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--every', type=float, default=3.0)
    ap.add_argument('--outdir', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'frame_dumps'))
    args = ap.parse_args()

    rclpy.init()
    node = FrameDumpNode(args.outdir, args.every)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info("收到终止信号, 停止抓取...")
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
