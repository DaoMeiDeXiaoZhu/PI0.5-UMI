# -*- coding: utf-8 -*-
"""
对 LeRobot 格式数据集中的鱼眼视频流做去畸变处理，输出新数据集。
只处理 pika_fish_l 视频，其余文件原样复制。

用法:
    python3 undistort_lerobot.py
"""

import cv2
import numpy as np
import os
import shutil
import subprocess
import json
from pathlib import Path

# ── 标定参数（640x480 原始分辨率）──────────────────────────────────────────────
K_ORIG = np.array([[201.89752656,   0.,         305.20820896],
                   [  0.,         201.78242147, 239.99741893],
                   [  0.,           0.,           1.        ]])
D      = np.array([[-0.02888546, 0.01593145, -0.00734619, 0.00067358]])
CALIB_SIZE = (640, 480)   # 标定时的分辨率 (w, h)

# ── 路径配置 ────────────────────────────────────────────────────────────────────
SRC_DIR  = Path("/home/user/umidata/pickup_0612/lerobot_data_15hz_relative_action_gripper")
DST_DIR  = Path("/home/user/umidata/pickup_0612/lerobot_data_15hz_relative_action_gripper_undistorted")
FISH_KEY = "observation.images.pika_fish_l"

# ── 去畸变参数 ──────────────────────────────────────────────────────────────────
# OUTPUT_FOCAL 是基于 CALIB_SIZE (640x480) 的参考焦距，与 infer_bridge_node_undistort.py 一致。
# 实际用于某分辨率时须按比例缩放，否则在小图上等效焦距被放大、视野严重缩水。
OUTPUT_FOCAL = 200   # 对应 640x480；在 224x224 上等效约 70/93


def scale_K(K, src_wh, dst_wh):
    """将相机内参矩阵从 src_wh 缩放到 dst_wh。"""
    sx = dst_wh[0] / src_wh[0]
    sy = dst_wh[1] / src_wh[1]
    Ks = K.copy().astype(np.float64)
    Ks[0, 0] *= sx;  Ks[0, 2] *= sx
    Ks[1, 1] *= sy;  Ks[1, 2] *= sy
    return Ks


def build_maps(video_wh):
    """预计算去畸变映射表（只算一次）。

    等价于 infer_bridge 的处理流程：
      在 CALIB_SIZE 上用 OUTPUT_FOCAL 去畸变 → resize 到 video_wh
    """
    K_vid = scale_K(K_ORIG, CALIB_SIZE, video_wh)
    w, h  = video_wh
    # 将参考焦距随分辨率同比缩放，保持与在线推理相同的视野
    fx_out = OUTPUT_FOCAL * w / CALIB_SIZE[0]   # 200 * 224/640 ≈ 70
    fy_out = OUTPUT_FOCAL * h / CALIB_SIZE[1]   # 200 * 224/480 ≈ 93
    K_new = np.array([[fx_out, 0.,    w / 2],
                      [0.,    fy_out, h / 2],
                      [0.,    0.,     1.   ]])
    map1, map2 = cv2.fisheye.initUndistortRectifyMap(
        K_vid, D, np.eye(3), K_new, (w, h), cv2.CV_16SC2
    )
    return map1, map2


def get_video_info(src_path: Path):
    """用 ffprobe 读取视频元数据，避免 OpenCV 触发 AV1 硬件解码失败。"""
    cmd = [
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=width,height,avg_frame_rate,nb_frames",
        "-of", "json", str(src_path)
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    stream = json.loads(result.stdout)["streams"][0]
    w, h   = int(stream["width"]), int(stream["height"])
    num, den = map(int, stream["avg_frame_rate"].split("/"))
    fps    = num / den
    total  = int(stream.get("nb_frames") or 0)
    return w, h, fps, total


def process_video(src_path: Path, dst_path: Path, map1, map2):
    dst_path.parent.mkdir(parents=True, exist_ok=True)

    w, h, fps, total = get_video_info(src_path)
    if w == 0 or h == 0:
        print(f"  [ERROR] cannot read metadata from {src_path}")
        return

    frame_bytes = w * h * 3  # BGR24

    # ffmpeg 软件解码（支持 AV1/av1，无需硬件加速）
    decode_cmd = [
        "ffmpeg", "-loglevel", "error",
        "-i", str(src_path),
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-"
    ]

    # 优先用 GPU 编码；失败则回退到 libx264
    for encoder in ["h264_nvenc", "libx264"]:
        encode_cmd = [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "rawvideo", "-vcodec", "rawvideo",
            "-s", f"{w}x{h}", "-pix_fmt", "bgr24", "-r", str(fps),
            "-i", "-",
            "-vcodec", encoder,
            "-pix_fmt", "yuv420p",
            "-crf" if encoder == "libx264" else "-cq", "23",
            str(dst_path)
        ]

        dec_proc = subprocess.Popen(decode_cmd, stdout=subprocess.PIPE,
                                    stderr=subprocess.DEVNULL)
        enc_proc = subprocess.Popen(encode_cmd, stdin=subprocess.PIPE,
                                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        count = 0
        ok    = True
        while True:
            raw = dec_proc.stdout.read(frame_bytes)
            if len(raw) < frame_bytes:
                break
            frame  = np.frombuffer(raw, dtype=np.uint8).reshape((h, w, 3))
            undist = cv2.remap(frame, map1, map2, cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            try:
                enc_proc.stdin.write(undist.tobytes())
            except BrokenPipeError:
                ok = False
                break
            count += 1
            if count % 500 == 0:
                print(f"    {count}/{total} frames", end="\r", flush=True)

        dec_proc.stdout.close()
        dec_proc.wait()
        enc_proc.stdin.close()
        enc_proc.wait()

        if ok and enc_proc.returncode == 0 and count > 0:
            print(f"    {count}/{total} frames  [{encoder}]     ")
            return
        else:
            print(f"    encoder {encoder} failed, trying next...")
            dst_path.unlink(missing_ok=True)

    print(f"  [ERROR] all encoders failed for {src_path}")


def copy_non_video(src_dir: Path, dst_dir: Path, skip_key: str):
    """复制除目标视频流以外的所有文件。"""
    for src_path in src_dir.rglob("*"):
        if not src_path.is_file():
            continue
        rel = src_path.relative_to(src_dir)
        # 跳过需要重新处理的视频流
        if skip_key in str(rel) and "videos" in str(rel):
            continue
        dst_path = dst_dir / rel
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_path, dst_path)


def update_info_json(dst_dir: Path):
    """更新 info.json 中鱼眼视频流的编码信息。"""
    info_path = dst_dir / "meta" / "info.json"
    with open(info_path) as f:
        info = json.load(f)

    if FISH_KEY in info["features"]:
        info["features"][FISH_KEY]["info"]["video.codec"] = "h264"

    with open(info_path, "w") as f:
        json.dump(info, f, indent=4)


def main():
    print(f"Source : {SRC_DIR}")
    print(f"Output : {DST_DIR}")
    print(f"OUTPUT_FOCAL = {OUTPUT_FOCAL}  (224x224 分辨率)\n")

    if DST_DIR.exists():
        print(f"Output directory already exists: {DST_DIR}")
        ans = input("Overwrite? [y/N] ").strip().lower()
        if ans != "y":
            print("Aborted.")
            return
        shutil.rmtree(DST_DIR)

    # ── 1. 复制非视频文件 ────────────────────────────────────────────────────────
    print("Copying non-video files...")
    copy_non_video(SRC_DIR, DST_DIR, FISH_KEY)
    print("Done.\n")

    # ── 2. 预计算映射表 ──────────────────────────────────────────────────────────
    map1, map2 = build_maps((224, 224))

    # ── 3. 处理鱼眼视频 ──────────────────────────────────────────────────────────
    video_src_dir = SRC_DIR / "videos" / FISH_KEY
    video_dst_dir = DST_DIR / "videos" / FISH_KEY

    video_files = sorted(video_src_dir.rglob("*.mp4"))
    print(f"Processing {len(video_files)} video file(s)...")

    for i, src_video in enumerate(video_files):
        rel      = src_video.relative_to(video_src_dir)
        dst_video = video_dst_dir / rel
        print(f"[{i+1}/{len(video_files)}] {rel}")
        process_video(src_video, dst_video, map1, map2)

    # ── 4. 更新 info.json ────────────────────────────────────────────────────────
    update_info_json(DST_DIR)
    print("\nAll done!")
    print(f"Output: {DST_DIR}")


if __name__ == "__main__":
    main()
