"""
遥操数据转换脚本 (15Hz) —— 三文件夹合并版
基于 hdf5_to_parquet_tele.py，仅改动：多输入目录合并 / 清空 BLACKLIST / 新输出目录。

数据源(合并):
  /home/user/umidata/0-26-07-06
  /home/user/umidata/0708_100es
  /home/user/umidata/3Dmousedata_pickup_basket_0708
输出:
  /home/user/umidata/lerobot_combined_0709_15hz

ACTION_STRIDE=2: 原始 30Hz 每隔一帧取一次 → 15Hz
State:  相对于 episode t=0 的绝对位姿 (8D: xyz + quat_xyzw + gripper)
Action: 当前帧到下下帧的 body-frame 增量 (8D: xyz + quat_xyzw + future_gripper)

相机 key:
  depth : cameraColor/pikaGripperDepthCamera
  fish  : cameraColor/pikaGripperFisheyeCamera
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

# ==================== 夹爪清洗 ====================
VALLEY_CLOSED_MAX = 0.55

def remove_transient_dips(g):
    g = g.astype(float).copy()
    n = len(g); i = 0
    while i < n - 1:
        baseline = g[i]; ref = g[i]; j = i + 1
        while j < n and g[j] >= ref - DIP_DROP_THRESH:
            if g[j] > ref: ref = g[j]
            j += 1
        if j >= n: break
        drop_start = j
        ls = max(0, drop_start - 30)
        inf = float(np.percentile(g[ls:drop_start], 90)) if drop_start > ls else 0.0
        baseline = max(baseline, inf)
        if baseline < DIP_OPEN_THRESH:
            i = drop_start; continue
        rt = baseline - DIP_RECOVERY_MARGIN; ri = None
        for k in range(drop_start + 1, min(drop_start + DIP_MAX_FRAMES + 1, n)):
            if g[k] >= rt:
                ce = min(k + DIP_CONFIRM_FRAMES, n)
                if g[k:ce].min() >= rt - 0.15: ri = k; break
        if ri is not None:
            pv = min(g[ri], baseline)
            g[drop_start:ri] = np.linspace(baseline, pv, ri - drop_start + 2)[1:-1]
            g[ri] = pv; i = ri
        else: i = drop_start
    return g


def remove_valley_spikes(g):
    g = g.copy(); n = len(g); i = 0
    while i < n - 1:
        if g[i] >= VALLEY_CLOSED_MAX:
            i += 1; continue
        baseline = g[i]; ref = g[i]; j = i + 1
        while j < n and g[j] <= ref + DIP_DROP_THRESH:
            if g[j] < ref: ref = g[j]
            j += 1
        if j >= n: break
        spike_start = j
        rt = baseline + DIP_RECOVERY_MARGIN; ri = None
        for k in range(spike_start + 1, min(spike_start + DIP_MAX_FRAMES + 1, n)):
            if g[k] <= rt:
                ce = min(k + DIP_CONFIRM_FRAMES, n)
                if g[k:ce].max() <= rt + 0.15: ri = k; break
        if ri is not None:
            pv = max(g[ri], baseline)
            g[spike_start:ri] = np.linspace(baseline, pv, ri - spike_start + 2)[1:-1]
            g[ri] = pv; i = ri
        else: i = spike_start
    return g

# ==================== 配置 ====================
TARGET_W, TARGET_H   = 224, 224
ACTION_STRIDE        = 2          # 30Hz → 15Hz
ORIGINAL_FPS         = 30
NEW_FPS              = ORIGINAL_FPS // ACTION_STRIDE   # 15

DEPTH_KEY = "cameraColor/pikaGripperDepthCamera"
FISH_KEY  = "cameraColor/pikaGripperFisheyeCamera"

# —— 三文件夹合并输入 ——
DATA_ROOTS = [
    Path("/home/user/umidata/0-26-07-06"),
    Path("/home/user/umidata/0708_100es"),
    Path("/home/user/umidata/3Dmousedata_pickup_basket_0708"),
]
OUTPUT_DIR = Path("/home/user/umidata/lerobot_combined_0709_15hz")
REPO_ID    = "lerobot_combined_0709_15hz"

# 新数据无已知坏 episode，黑名单置空（原脚本的索引只对 tele_pickup_data 有效）
BLACKLIST = set()

GRIPPER_DELTA            = 0.5
GRIPPER_PHASE_SMOOTH     = 15   # 平滑窗口（帧），用于相位检测
GRIPPER_PHASE_HYSTERESIS = 0.15
GRIPPER_PHASE_MIN_DIST   = 30   # 两个谷之间最小间隔（帧），防止同次夹取被分裂

# 瞬态尖峰清洗参数
DIP_DROP_THRESH   = 0.3   # 下降幅度阈值
DIP_MAX_FRAMES    = 60    # 最大持续帧数（2s@30Hz），超过则视为真实夹取
DIP_RECOVERY_MARGIN = 0.1 # 回升必须恢复到 stable_val - 0.1 以上
DIP_CONFIRM_FRAMES  = 3   # 回升后需维持的帧数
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


# ==================== 主流程 ====================
def main():
    # 逐个输入目录 sorted(rglob) 后拼接，保持每个文件夹内的稳定顺序
    h5_files = []
    for root in DATA_ROOTS:
        found = sorted(root.rglob("data.hdf5"))
        print(f"  {root.name}: {len(found)} 个 episode")
        h5_files += found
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
        repo_id=REPO_ID,
        fps=NEW_FPS,
        features=features,
        root=OUTPUT_DIR,
        use_videos=True,
    )

    for ep_idx, h5_path in enumerate(h5_files):
        print(f"\n[{ep_idx+1}/{total}] {h5_path}")
        f = h5py.File(h5_path, 'r')

        depth_frames = get_video_frames(f, DEPTH_KEY)
        fish_frames  = get_video_frames(f, FISH_KEY)

        all_eef_poses = f['eef_pose'][:]
        num_frames    = all_eef_poses.shape[0]
        raw_instr     = get_safe_val(f, 'language_instruction', 0) or get_safe_val(f, 'instruction', 0)
        instruction   = str(raw_instr) if raw_instr is not None else "robot task"

        g = all_eef_poses[:, 6]
        g = remove_transient_dips(g)
        g = remove_valley_spikes(g)
        all_eef_poses[:, 6] = medfilt(g.astype(float), 5)

        T_t0_inv  = np.linalg.inv(get_transform_matrix(all_eef_poses[0]))
        last_quat = None

        gripper_phases = detect_gripper_phases(all_eef_poses[:, 6])
        _names = ['靠近', '夹取', '运输', '放开']
        print("  阶段: " + "  ".join(
            f"{_names[ph]}={np.sum(gripper_phases == ph)}" for ph in range(4)
        ))

        for i in tqdm(range(0, num_frames - ACTION_STRIDE, ACTION_STRIDE), desc=f"ep{ep_idx}"):
            img_idx  = min(i, len(depth_frames) - 1)
            eef_curr = all_eef_poses[i].copy()
            eef_next = all_eef_poses[i + ACTION_STRIDE].copy()
            eef_curr[6] = apply_gripper_delta(eef_curr[6], gripper_phases[i])
            eef_next[6] = apply_gripper_delta(eef_next[6], gripper_phases[i + ACTION_STRIDE])

            state_8d, last_quat = get_absolute_pose_8d(eef_curr, T_t0_inv, last_quat)
            action_8d           = get_action_8d(eef_curr, eef_next)

            dataset.add_frame({
                "observation.images.pika_depth_l": to_tensor(depth_frames[img_idx]),
                "observation.images.pika_fish_l":  to_tensor(fish_frames[img_idx]),
                "observation.state": torch.from_numpy(state_8d),
                "action":            torch.from_numpy(action_8d),
                "task":              instruction,
            })

        dataset.save_episode()
        f.close()

    dataset.finalize()
    print(f"\n转换完成！共 {total} 个 episodes")
    print(f"输出: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
