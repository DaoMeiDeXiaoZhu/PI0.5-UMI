"""
遥操数据转换脚本 (15Hz)
数据源: /home/user/umidata/tele_pickup_data
输出:   /home/user/umidata/lerobot_tele_15hz

ACTION_STRIDE=2: 原始 30Hz 每隔一帧取一次 → 15Hz
State:  相对于 episode t=0 的绝对位姿 (8D: xyz + quat_xyzw + gripper)
Action: 当前帧到下下帧的 body-frame 增量 (8D: xyz + quat_xyzw + future_gripper)

相机 key:
  depth : cameraColor/pikaGripperDepthCamera
  fish  : cameraColor/pikaGripperFisheyeCamera

剔除的异常 episode（索引按 sorted rglob 顺序）:
  52  → episode145  (73.7s，操作异常拖慢)
  171 → episode73   (末尾失败重试，z无抬升)
  185 → episode86   (6次抓取挤30s，部分夹取失败)
"""

import h5py
import numpy as np
import cv2
import base64
import torch
from tqdm import tqdm
from pathlib import Path
from lerobot.datasets.lerobot_dataset import LeRobotDataset
import tempfile
import os
import shutil
from scipy.spatial.transform import Rotation as R
from scipy.signal import find_peaks, medfilt
from concurrent.futures import ThreadPoolExecutor, as_completed
import queue
import threading

# ==================== 夹爪清洗 ====================
def remove_transient_dips(g):
    """移除开启状态下的瞬态尖峰：下降>0.3且在2s内回升则视为噪声填平。"""
    g = g.astype(float).copy()
    n = len(g)
    i = 0
    while i < n - 1:
        ref = g[i]
        j = i + 1
        while j < n and g[j] >= ref - DIP_DROP_THRESH:
            if g[j] > ref:
                ref = g[j]
            j += 1
        if j >= n:
            break
        stable_val = ref
        drop_start = j
        if stable_val < DIP_OPEN_THRESH:   # 夹爪已关闭，跳过
            i = drop_start
            continue
        recovery_thresh = stable_val - DIP_RECOVERY_MARGIN
        recovery_idx = None
        for k in range(drop_start + 1, min(drop_start + DIP_MAX_FRAMES + 1, n)):
            if g[k] >= recovery_thresh:
                confirm_end = min(k + DIP_CONFIRM_FRAMES, n)
                if g[k:confirm_end].min() >= recovery_thresh - 0.15:
                    recovery_idx = k
                    break
        if recovery_idx is not None:
            post_val = g[recovery_idx]
            g[drop_start:recovery_idx] = np.linspace(
                stable_val, post_val, recovery_idx - drop_start + 2)[1:-1]
            i = recovery_idx
        else:
            i = drop_start
    return medfilt(g, 5)

# ==================== 配置 ====================
TARGET_W, TARGET_H   = 224, 224
ACTION_STRIDE        = 2          # 30Hz → 15Hz
ORIGINAL_FPS         = 30
NEW_FPS              = ORIGINAL_FPS // ACTION_STRIDE   # 15

DEPTH_KEY = "cameraColor/pikaDepthCamera"
FISH_KEY  = "cameraColor/pikaFisheyeCamera"

DATA_ROOT  = Path("/home/user/umidata/pika_pickup_0707_203episodes_fast")
OUTPUT_DIR = Path("/home/user/umidata/lerobot_pika_pickup_0707_203episodes_fast_15hz")

# 按 sorted(rglob("data.hdf5")) 的顺序索引
# ep52  (episode145): 73.7s，抓取次数异常多
# ep171 (episode73):  末尾连续小谷+z无抬升，疑似失败重试
# ep177 (episode79):  t=27-42s 反复振荡夹取，异常操作
# ep185 (episode86):  6次抓取挤在30s内，部分夹取后z无抬升
# BLACKLIST = {52, 171, 177, 185}
BLACKLIST = {}

GRIPPER_DELTA            = 0.5
GRIPPER_PHASE_SMOOTH     = 15   # 平滑窗口（帧），用于相位检测
GRIPPER_PHASE_HYSTERESIS = 0.15
GRIPPER_PHASE_MIN_DIST   = 30   # 两个谷之间最小间隔（帧），防止同次夹取被分裂

# 瞬态尖峰清洗参数
DIP_DROP_THRESH   = 0.3   # 下降幅度阈值
DIP_MAX_FRAMES    = 60    # 最大持续帧数（2s@30Hz），超过则视为真实夹取
DIP_RECOVERY_MARGIN = 0.1 # 回升必须恢复到 stable_val - 0.1 以上
DIP_CONFIRM_FRAMES  = 10  # 回升后需维持的帧数
DIP_OPEN_THRESH     = 0.8 # 只处理夹爪处于开启状态（>0.8）时的下降

# ==================== 辅助函数 ====================
def get_transform_matrix(eef_pos):
    r = R.from_euler('xyz', eef_pos[3:6])
    T = np.eye(4)
    T[:3, :3] = r.as_matrix()
    T[:3, 3]  = eef_pos[0:3]
    return T


def get_absolute_pose_8d(eef_pose_current, T_t0_inv, last_quat=None):
    T_curr = get_transform_matrix(eef_pose_current)
    T_rel  = T_t0_inv @ T_curr
    pos    = T_rel[:3, 3]
    quat   = R.from_matrix(T_rel[:3, :3]).as_quat()
    if last_quat is not None:
        if np.dot(quat, last_quat) < 0:
            quat = -quat
    elif quat[3] < 0:
        quat = -quat
    gripper = np.array([eef_pose_current[6]])
    return np.concatenate([pos, quat, gripper]).astype(np.float32), quat


def get_action_8d(eef_pose_current, eef_pose_future):
    T_curr   = get_transform_matrix(eef_pose_current)
    T_future = get_transform_matrix(eef_pose_future)
    T_delta  = np.linalg.inv(T_curr) @ T_future
    pos  = T_delta[:3, 3]
    quat = R.from_matrix(T_delta[:3, :3]).as_quat()
    if quat[3] < 0:
        quat = -quat
    gripper = np.array([eef_pose_future[6]])
    return np.concatenate([pos, quat, gripper]).astype(np.float32)


def get_video_frames(f, key, target_size=(TARGET_W, TARGET_H)):
    video_b64 = f[key][()]
    if isinstance(video_b64, bytes):
        video_b64 = video_b64.decode('utf-8')
    video_binary = base64.b64decode(video_b64)
    tmp = tempfile.NamedTemporaryFile(suffix='.mp4', delete=False)
    tmp.write(video_binary)
    tmp_path = tmp.name
    tmp.close()
    cap = cv2.VideoCapture(tmp_path)
    frames = []
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.resize(frame, target_size, interpolation=cv2.INTER_AREA)
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    cap.release()
    if os.path.exists(tmp_path):
        os.remove(tmp_path)
    return frames


def get_safe_val(h5_file, path, index=None):
    if path not in h5_file:
        return None
    item = h5_file[path]
    if item.shape == ():
        val = item[()]
    else:
        val = item[min(index, item.shape[0] - 1)] if index is not None else item[:]
    if isinstance(val, bytes):
        val = val.decode('utf-8')
    return val


def to_tensor(img_np):
    return torch.from_numpy(img_np).permute(2, 0, 1).to(torch.uint8).contiguous()


def detect_gripper_phases(gripper_values):
    """
    多谷值夹爪阶段检测:
      0=靠近  1=夹取  2=运输  3=放开
    每个谷对应一次夹取-运输周期，正常数据有 2-3+ 个谷。
    """
    n = len(gripper_values)
    g = np.array(gripper_values, dtype=float)
    if n > GRIPPER_PHASE_SMOOTH:
        kernel   = np.ones(GRIPPER_PHASE_SMOOTH) / GRIPPER_PHASE_SMOOTH
        g_smooth = np.convolve(g, kernel, mode='same')
    else:
        g_smooth = g.copy()

    valleys, _ = find_peaks(-g_smooth, prominence=GRIPPER_PHASE_HYSTERESIS,
                            distance=GRIPPER_PHASE_MIN_DIST)
    if len(valleys) == 0:
        valleys = np.array([int(np.argmin(g_smooth))])

    phases = np.zeros(n, dtype=int)
    prev_release       = 0
    last_release_start = n

    for min_idx in valleys:
        threshold   = g_smooth[min_idx] + GRIPPER_PHASE_HYSTERESIS
        grasp_start = prev_release
        for i in range(min_idx, prev_release - 1, -1):
            if g_smooth[i] > threshold:
                grasp_start = i + 1
                break
        release_start = n
        for i in range(min_idx, n):
            if g_smooth[i] > threshold:
                release_start = i
                break
        phases[grasp_start:min_idx]   = 1
        phases[min_idx:release_start] = 2
        prev_release       = release_start
        last_release_start = release_start

    phases[last_release_start:] = 3
    return phases


def apply_gripper_delta(gripper_val, phase):
    if phase in (1, 2):
        return max(float(gripper_val) - GRIPPER_DELTA, 1e-6)
    return float(gripper_val)


def process_single_episode(h5_path):
    """并发处理单个 episode，返回已准备好的帧数据列表。"""
    with h5py.File(h5_path, 'r') as f:
        depth_frames = get_video_frames(f, DEPTH_KEY)
        fish_frames = get_video_frames(f, FISH_KEY)

        all_eef_poses = f['eef_pose'][:]
        num_frames = all_eef_poses.shape[0]
        raw_instr = get_safe_val(f, 'language_instruction', 0) or get_safe_val(f, 'instruction', 0)
        instruction = str(raw_instr) if raw_instr is not None else "robot task"

        all_eef_poses[:, 6] = remove_transient_dips(all_eef_poses[:, 6])

        T_t0_inv = np.linalg.inv(get_transform_matrix(all_eef_poses[0]))
        last_quat = None
        gripper_phases = detect_gripper_phases(all_eef_poses[:, 6])

        episode_frames = []
        for i in range(0, num_frames - ACTION_STRIDE, ACTION_STRIDE):
            img_idx = min(i, len(depth_frames) - 1)
            eef_curr = all_eef_poses[i].copy()
            eef_next = all_eef_poses[i + ACTION_STRIDE].copy()
            eef_curr[6] = apply_gripper_delta(eef_curr[6], gripper_phases[i])
            eef_next[6] = apply_gripper_delta(eef_next[6], gripper_phases[i + ACTION_STRIDE])

            state_8d, last_quat = get_absolute_pose_8d(eef_curr, T_t0_inv, last_quat)
            action_8d = get_action_8d(eef_curr, eef_next)

            episode_frames.append({
                "depth": depth_frames[img_idx],
                "fish": fish_frames[img_idx],
                "state": state_8d,
                "action": action_8d,
                "task": instruction,
            })

    return episode_frames

# ==================== 主流程 ====================
def main():
    h5_files = sorted(DATA_ROOT.rglob("data.hdf5"))
    print(f"共找到 {len(h5_files)} 个 episode，黑名单剔除 {len(BLACKLIST)} 个")

    h5_files = [f for i, f in enumerate(h5_files) if i not in BLACKLIST]
    total = len(h5_files)
    print(f"实际转换: {total} 个 episode")

    if OUTPUT_DIR.exists():
        print(f"清理旧目录: {OUTPUT_DIR}")
        shutil.rmtree(OUTPUT_DIR)

    features = {
        "observation.images.pika_depth_l": {
            "dtype": "video",
            "shape": (3, TARGET_H, TARGET_W),
            "names": ["channels", "height", "width"],
        },
        "observation.images.pika_fish_l": {
            "dtype": "video",
            "shape": (3, TARGET_H, TARGET_W),
            "names": ["channels", "height", "width"],
        },
        "observation.state": {"dtype": "float32", "shape": (8,)},
        "action":            {"dtype": "float32", "shape": (8,)},
    }

    dataset = LeRobotDataset.create(
        repo_id="lerobot_tele_15hz",
        fps=NEW_FPS,
        features=features,
        root=OUTPUT_DIR,
        use_videos=True,
        # Use a small pool of processes for image IO and multiple threads per process
        image_writer_processes=max(1, (os.cpu_count() or 1) // 4),
        image_writer_threads=min(8, max(1, os.cpu_count() or 1)),
        # Keep batch encoding disabled to avoid prior metadata bug
        batch_encoding_size=1,
        metadata_buffer_size=50,
        encoder_threads=max(1, (os.cpu_count() or 1) // 2),
        # Enable streaming encoding to encode video frames as they arrive
        streaming_encoding=True,
        encoder_queue_maxsize=200,
    )

    num_workers = min(24, max(1, os.cpu_count() or 1))
    print(f"使用 {num_workers} 个线程并行处理 episode")

    # 第一步：线程池并行处理所有 episode（读取、解码、计算）
    print("并行预处理所有 episode...")
    results_dict = {}
    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        # 用 as_completed 让线程真正并行工作，不阻塞
        futures = {
            executor.submit(process_single_episode, h5_path): idx
            for idx, h5_path in enumerate(h5_files)
        }
        with tqdm(total=total, desc="Processing") as pbar:
            for future in as_completed(futures):
                idx = futures[future]
                try:
                    episode_frames = future.result()
                    results_dict[idx] = episode_frames
                    pbar.update(1)
                except Exception as e:
                    print(f"Error: {e}")
                    results_dict[idx] = None
                    pbar.update(1)
    
    # 第二步：主线程按原始顺序写入结果
    print("写入数据集...")
    with tqdm(total=total, desc="Writing") as pbar:
        for idx in range(total):
            episode_frames = results_dict.get(idx)
            if episode_frames:
                for frame in episode_frames:
                    # frame contains numpy arrays already; pass them directly to avoid conversions
                    dataset.add_frame({
                        "observation.images.pika_depth_l": frame["depth"],
                        "observation.images.pika_fish_l":  frame["fish"],
                        "observation.state": frame["state"],
                        "action":            frame["action"],
                        "task":              frame["task"],
                    })
                dataset.save_episode()
            pbar.update(1)

    dataset.finalize()
    print(f"\n转换完成！共 {total} 个 episodes")
    print(f"输出: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()