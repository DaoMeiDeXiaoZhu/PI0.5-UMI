"""
Step 2: 读取 infer_trajectory.py 保存的 .npz，在 RViz 中发布轨迹 markers。

用法 (需要 ROS2 Humble, Python 3.10):
    source /opt/ros/humble/setup.bash
    python3.10 tools/viz_rviz.py [--npz /tmp/traj.npz] [--frame world]

RViz 显示内容:
  - 绿色细线        : GT 状态轨迹 (XYZ)
  - 红色细线        : 模型预测轨迹 (每帧 chunk[0] XYZ)
  - GT 小坐标系     : 绿调 RGB 轴，每隔几帧一个 (dim3-5 为 RPY)
  - Pred 小坐标系   : 红调 RGB 轴
  - 蓝色线段        : 每帧 GT → 预测 误差向量
  - 黄色线束        : 完整 chunk 预测路径

订阅 /traj_markers 即可在 RViz 中查看。
"""

import argparse
import sys

sys.path.insert(0, "/opt/ros/humble/lib/python3.10/dist-packages")

import numpy as np
from scipy.spatial.transform import Rotation
import rclpy
from rclpy.node import Node
from std_msgs.msg import Header
from geometry_msgs.msg import Point, Vector3
from std_msgs.msg import ColorRGBA
from visualization_msgs.msg import Marker, MarkerArray


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--npz", type=str, default="/tmp/traj.npz")
    p.add_argument("--frame", type=str, default="world", help="RViz fixed frame")
    p.add_argument("--hz", type=float, default=2.0, help="publish rate")
    p.add_argument("--chunk-every", type=int, default=5,
                   help="show full chunk every N sampled frames")
    p.add_argument("--frame-every", type=int, default=3,
                   help="draw coordinate frame every N sampled frames")
    p.add_argument("--axis-len", type=float, default=0.025,
                   help="length of each axis in the coordinate frame (meters)")
    p.add_argument("--euler", type=str, default="xyz",
                   help="scipy euler convention for dim3-5, e.g. 'xyz' 'zyx' 'ZYX'")
    return p.parse_args()


# ── 基础工具 ──────────────────────────────────────────────────────────────

def make_header(frame_id: str) -> Header:
    h = Header()
    h.frame_id = frame_id
    return h


def pt(x, y, z) -> Point:
    p = Point()
    p.x, p.y, p.z = float(x), float(y), float(z)
    return p


def col(r, g, b, a=1.0) -> ColorRGBA:
    c = ColorRGBA()
    c.r, c.g, c.b, c.a = float(r), float(g), float(b), float(a)
    return c


def base_marker(ns, mid, mtype, frame_id) -> Marker:
    m = Marker()
    m.header = make_header(frame_id)
    m.ns = ns
    m.id = mid
    m.type = mtype
    m.action = Marker.ADD
    m.pose.orientation.w = 1.0
    return m


# ── 坐标系绘制 ────────────────────────────────────────────────────────────

def build_frame_markers(
    arr: np.ndarray,       # [N, 14]: dim0-2=xyz, dim3-5=RPY
    frame_id: str,
    ns_prefix: str,        # "gt_frames" 或 "pred_frames"
    mid_start: int,
    frame_every: int,
    axis_len: float,
    euler_convention: str,
    # 颜色因子：GT 用饱和色，pred 用半透明淡色
    x_col, y_col, z_col,
) -> tuple[list[Marker], int]:
    """
    在 arr 的每 frame_every 个点上画一个小坐标系。
    每个坐标系 = 3 条轴线，用同一 LINE_LIST marker（按颜色分三个 marker）表示。
    返回 (markers_list, 下一个可用 mid)
    """
    mid = mid_start
    indices = list(range(0, len(arr), frame_every))

    # 三个 LINE_LIST，分别对应 X/Y/Z 轴
    mx = base_marker(f"{ns_prefix}_x", mid, Marker.LINE_LIST, frame_id); mid += 1
    my = base_marker(f"{ns_prefix}_y", mid, Marker.LINE_LIST, frame_id); mid += 1
    mz = base_marker(f"{ns_prefix}_z", mid, Marker.LINE_LIST, frame_id); mid += 1

    mx.scale.x = my.scale.x = mz.scale.x = 0.002
    mx.color = col(*x_col)
    my.color = col(*y_col)
    mz.color = col(*z_col)

    for i in indices:
        pos = arr[i, :3]
        rpy = arr[i, 3:6]
        rot = Rotation.from_euler(euler_convention, rpy).as_matrix()  # 3×3

        origin = pt(*pos)
        tip_x  = pt(*(pos + axis_len * rot[:, 0]))
        tip_y  = pt(*(pos + axis_len * rot[:, 1]))
        tip_z  = pt(*(pos + axis_len * rot[:, 2]))

        mx.points += [origin, tip_x]
        my.points += [origin, tip_y]
        mz.points += [origin, tip_z]

    return [mx, my, mz], mid


# ── 主 marker 构建 ────────────────────────────────────────────────────────

def build_markers(
    npz_path: str,
    frame_id: str,
    chunk_every: int,
    frame_every: int,
    axis_len: float,
    euler_convention: str,
) -> MarkerArray:

    data = np.load(npz_path)
    gt_path     = data["gt_path"]      # [N, 14]
    pred_step0  = data["pred_step0"]   # [N, 14]
    pred_chunks = data["pred_chunks"]  # [N, chunk_size, 14]
    N = len(gt_path)

    markers = []
    mid = 0

    # ── 1. GT 轨迹线（绿色）─────────────────────────────────────────────
    m = base_marker("gt_line", mid, Marker.LINE_STRIP, frame_id); mid += 1
    m.scale.x = 0.003
    m.color = col(0.1, 0.9, 0.1)
    m.points = [pt(*gt_path[i, :3]) for i in range(N)]
    markers.append(m)

    # ── 2. Pred 轨迹线（红色）───────────────────────────────────────────
    m = base_marker("pred_line", mid, Marker.LINE_STRIP, frame_id); mid += 1
    m.scale.x = 0.003
    m.color = col(0.9, 0.1, 0.1)
    m.points = [pt(*pred_step0[i, :3]) for i in range(N)]
    markers.append(m)

    # ── 3. GT 小坐标系（每 frame_every 帧）──────────────────────────────
    #   X轴红(深)  Y轴绿(深)  Z轴蓝(深)
    frame_ms, mid = build_frame_markers(
        gt_path, frame_id, "gt_frames", mid,
        frame_every, axis_len, euler_convention,
        x_col=(0.9, 0.1, 0.1, 1.0),
        y_col=(0.1, 0.85, 0.1, 1.0),
        z_col=(0.1, 0.1, 0.9, 1.0),
    )
    markers.extend(frame_ms)

    # ── 4. Pred 小坐标系（每 frame_every 帧）────────────────────────────
    #   X轴橙  Y轴青  Z轴紫  + 半透明，便于与 GT 区分
    frame_ms, mid = build_frame_markers(
        pred_step0, frame_id, "pred_frames", mid,
        frame_every, axis_len, euler_convention,
        x_col=(1.0, 0.5, 0.0, 0.8),
        y_col=(0.0, 0.9, 0.8, 0.8),
        z_col=(0.7, 0.0, 0.9, 0.8),
    )
    markers.extend(frame_ms)

    # ── 5. GT 采样球（绿色小球）─────────────────────────────────────────
    m = base_marker("gt_points", mid, Marker.SPHERE_LIST, frame_id); mid += 1
    m.scale = Vector3(x=0.006, y=0.006, z=0.006)
    m.points = [pt(*gt_path[i, :3]) for i in range(N)]
    m.colors = [col(0.1, 0.9, 0.1, 0.7)] * N
    markers.append(m)

    # ── 6. Pred 采样球（红色小球）───────────────────────────────────────
    m = base_marker("pred_points", mid, Marker.SPHERE_LIST, frame_id); mid += 1
    m.scale = Vector3(x=0.006, y=0.006, z=0.006)
    m.points = [pt(*pred_step0[i, :3]) for i in range(N)]
    m.colors = [col(0.9, 0.1, 0.1, 0.7)] * N
    markers.append(m)

    # ── 7. 误差向量（GT → Pred，蓝色细线）──────────────────────────────
    m = base_marker("error_lines", mid, Marker.LINE_LIST, frame_id); mid += 1
    m.scale.x = 0.0015
    m.color = col(0.3, 0.5, 1.0, 0.5)
    for i in range(N):
        m.points.append(pt(*gt_path[i, :3]))
        m.points.append(pt(*pred_step0[i, :3]))
    markers.append(m)

    # ── 8. 完整 chunk 预测束（黄色，每隔 chunk_every 帧）────────────────
    m = base_marker("pred_chunks", mid, Marker.LINE_LIST, frame_id); mid += 1
    m.scale.x = 0.0012
    m.color = col(1.0, 0.85, 0.0, 0.45)
    for i in range(0, N, chunk_every):
        chunk = pred_chunks[i]      # [chunk_size, 14]
        for t in range(len(chunk) - 1):
            m.points.append(pt(*chunk[t,   :3]))
            m.points.append(pt(*chunk[t+1, :3]))
    markers.append(m)

    # ── 9. 文字标注（起点/终点）─────────────────────────────────────────
    def text_marker(label, pos, c):
        nonlocal mid
        m = base_marker("labels", mid, Marker.TEXT_VIEW_FACING, frame_id); mid += 1
        m.pose.position = pt(pos[0], pos[1], pos[2] + 0.03)
        m.scale.z = 0.018
        m.color = col(*c)
        m.text = label
        return m

    markers.append(text_marker("GT  start",  gt_path[0,  :3], (0.1, 0.9, 0.1)))
    markers.append(text_marker("GT  end",    gt_path[-1, :3], (0.1, 0.9, 0.1)))
    markers.append(text_marker("Pred start", pred_step0[0, :3], (1.0, 0.5, 0.0)))

    # ── 10. 图例（固定位置文字）─────────────────────────────────────────
    legend_x = gt_path[:, 0].max() + 0.05
    legend_y = gt_path[:, 1].mean()
    legend_z = gt_path[:, 2].max() + 0.05
    for k, (txt, c) in enumerate([
        ("GT traj (green)", (0.1, 0.9, 0.1)),
        ("Pred traj (red)",  (0.9, 0.1, 0.1)),
        ("GT frame: R=X G=Y B=Z", (0.8, 0.8, 0.8)),
        ("Pred frame: O=X C=Y P=Z", (0.8, 0.8, 0.8)),
    ]):
        m = base_marker("legend", mid, Marker.TEXT_VIEW_FACING, frame_id); mid += 1
        m.pose.position = pt(legend_x, legend_y, legend_z - k * 0.025)
        m.scale.z = 0.015
        m.color = col(*c)
        m.text = txt
        markers.append(m)

    ma = MarkerArray()
    ma.markers = markers
    return ma


# ── ROS 节点 ──────────────────────────────────────────────────────────────

class TrajVisNode(Node):
    def __init__(self, args):
        super().__init__("traj_vis")
        self.pub = self.create_publisher(MarkerArray, "/traj_markers", 10)
        self.markers = build_markers(
            args.npz, args.frame, args.chunk_every,
            args.frame_every, args.axis_len, args.euler,
        )
        self.timer = self.create_timer(1.0 / args.hz, self.publish)
        self.get_logger().info(
            f"发布 {len(self.markers.markers)} 个 markers → /traj_markers  "
            f"(frame={args.frame}, axis_len={args.axis_len}m, euler={args.euler})"
        )

    def publish(self):
        from rclpy.clock import Clock
        now = Clock().now().to_msg()
        for m in self.markers.markers:
            m.header.stamp = now
        self.pub.publish(self.markers)


def main():
    args = parse_args()
    rclpy.init()
    node = TrajVisNode(args)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
