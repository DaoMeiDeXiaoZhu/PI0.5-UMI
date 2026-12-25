"""
均衡混合数据集转换脚本 (15Hz) —— task1/task2 帧数1:1 + 交叉排列 · 多进程版

  数据集                              数量      相机 key          任务
  tele_pickup_data               200(-4)   pikaGripper*      task1
  pickup_0612                       211    pika*（无Gripper）  task1
  0708_100es                        101    pikaGripper*      task1
  3Dmousedata_pickup_basket_0709    若干*   pikaGripper*      task2
  (* task2 按帧数贪心选取，累计帧数 >= task1 总帧数后停止)

排列方式: task1[0], task2[0], task1[1], task2[1], ... (交叉，取 zip 短边)
任务名: 只读 language_instruction 字段

输出:
  /home/user/umidata/lerobot_tele0612_framebalanced_15hz
"""

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import h5py
import numpy as np
import cv2
import base64
import torch
import tempfile
import shutil
from tqdm import tqdm
from pathlib import Path
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from scipy.spatial.transform import Rotation as R
from scipy.signal import find_peaks, medfilt
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp

cv2.setNumThreads(1)

# ==================== 配置 ====================
TARGET_W, TARGET_H = 224, 224
ACTION_STRIDE      = 2
ORIGINAL_FPS       = 30
NEW_FPS            = ORIGINAL_FPS // ACTION_STRIDE   # 15

TASK1_CONFIGS = [
    {
        "name":      "tele",
        "root":      "/home/user/umidata/tele_pickup_data",
        "depth_key": "cameraColor/pikaGripperDepthCamera",
        "fish_key":  "cameraColor/pikaGripperFisheyeCamera",
        "blacklist": {52, 171, 177, 185},
    },
    {
        "name":      "0612",
        "root":      "/home/user/umidata/pickup_0612",
        "depth_key": "cameraColor/pikaDepthCamera",
        "fish_key":  "cameraColor/pikaFisheyeCamera",
        "blacklist": set(),
    },
    {
        "name":      "0708",
        "root":      "/home/user/umidata/0708_100es",
        "depth_key": "cameraColor/pikaGripperDepthCamera",
        "fish_key":  "cameraColor/pikaGripperFisheyeCamera",
        "blacklist": set(),
    },
]
TASK2_ROOT      = Path("/home/user/umidata/3Dmousedata_pickup_basket_0709")
TASK2_DEPTH_KEY = "cameraColor/pikaGripperDepthCamera"
TASK2_FISH_KEY  = "cameraColor/pikaGripperFisheyeCamera"
OUTPUT_DIR = Path("/home/user/umidata/lerobot_tele0612_framebalanced_15hz")
REPO_ID    = "lerobot_tele0612_framebalanced_15hz"

_NCPU           = os.cpu_count() or 8
NUM_WORKERS     = min(12, _NCPU)
ENCODER_THREADS = min(16, _NCPU)
MAX_INFLIGHT    = max(4, NUM_WORKERS)

VALLEY_CLOSED_MAX        = 0.55
GRIPPER_DELTA            = 0.5
GRIPPER_PHASE_SMOOTH     = 15
GRIPPER_PHASE_HYSTERESIS = 0.15
GRIPPER_PHASE_MIN_DIST   = 30
DIP_DROP_THRESH          = 0.3
DIP_MAX_FRAMES           = 60
DIP_RECOVERY_MARGIN      = 0.1
DIP_CONFIRM_FRAMES       = 3
DIP_OPEN_THRESH          = 0.8

# ==================== 夹爪清洗 ====================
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
    return np.concatenate([pos, quat, [eef_pose_current[6]]]).astype(np.float32), quat


def get_action_8d(eef_pose_current, eef_pose_future):
    T_curr   = get_transform_matrix(eef_pose_current)
    T_future = get_transform_matrix(eef_pose_future)
    T_delta  = np.linalg.inv(T_curr) @ T_future
    pos  = T_delta[:3, 3]
    quat = R.from_matrix(T_delta[:3, :3]).as_quat()
    if quat[3] < 0:
        quat = -quat
    return np.concatenate([pos, quat, [eef_pose_future[6]]]).astype(np.float32)


def get_video_frames(f, key):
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
        frame = cv2.resize(frame, (TARGET_W, TARGET_H), interpolation=cv2.INTER_AREA)
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    cap.release()
    if os.path.exists(tmp_path):
        os.remove(tmp_path)
    return frames


def detect_gripper_phases(gripper_values):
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
                grasp_start = i + 1; break
        release_start = n
        for i in range(min_idx, n):
            if g_smooth[i] > threshold:
                release_start = i; break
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


# ==================== worker ====================
def _init_worker():
    cv2.setNumThreads(1)
    try:
        os.sched_setaffinity(0, set(range(os.cpu_count())))
    except Exception:
        pass


def process_single_episode(args):
    """args = (h5_path, depth_key, fish_key)
    返回 (frames, log_str)；frames 为 [{depth,fish(HWC uint8), state,action(np), task}]。
    """
    h5_path, depth_key, fish_key = args
    with h5py.File(h5_path, 'r') as f:
        depth_frames = get_video_frames(f, depth_key)
        fish_frames  = get_video_frames(f, fish_key)

        all_eef_poses = f['eef_pose'][:]
        num_frames    = all_eef_poses.shape[0]

        raw = f.get('language_instruction')
        if raw is not None:
            val = raw[()]
            instruction = val.decode('utf-8') if isinstance(val, bytes) else str(val)
        else:
            instruction = "robot task"

        g = all_eef_poses[:, 6]
        g = remove_transient_dips(g)
        g = remove_valley_spikes(g)
        all_eef_poses[:, 6] = medfilt(g.astype(float), 5)

        T_t0_inv       = np.linalg.inv(get_transform_matrix(all_eef_poses[0]))
        last_quat      = None
        gripper_phases = detect_gripper_phases(all_eef_poses[:, 6])

        frames = []
        for i in range(0, num_frames - ACTION_STRIDE, ACTION_STRIDE):
            img_idx  = min(i, len(depth_frames) - 1)
            eef_curr = all_eef_poses[i].copy()
            eef_next = all_eef_poses[i + ACTION_STRIDE].copy()
            eef_curr[6] = apply_gripper_delta(eef_curr[6], gripper_phases[i])
            eef_next[6] = apply_gripper_delta(eef_next[6], gripper_phases[i + ACTION_STRIDE])

            state_8d, last_quat = get_absolute_pose_8d(eef_curr, T_t0_inv, last_quat)
            action_8d           = get_action_8d(eef_curr, eef_next)
            frames.append({
                "depth":  depth_frames[img_idx],
                "fish":   fish_frames[img_idx],
                "state":  state_8d,
                "action": action_8d,
                "task":   instruction,
            })

    _names = ['靠近', '夹取', '运输', '放开']
    log = f"{Path(h5_path).parent.name}  帧={len(frames)}  " + " ".join(
        f"{_names[ph]}={int(np.sum(gripper_phases == ph))}" for ph in range(4))
    return frames, log


def to_tensor(img_np):
    return torch.from_numpy(np.ascontiguousarray(img_np)).permute(2, 0, 1).to(torch.uint8).contiguous()


def _get_frame_count(h5_path: Path) -> int:
    """快速读取 HDF5 的 eef_pose 长度，计算降采样后实际帧数。"""
    with h5py.File(h5_path, 'r') as f:
        n = f['eef_pose'].shape[0]
    return len(range(0, n - ACTION_STRIDE, ACTION_STRIDE))


# ==================== 主流程 ====================
def main():
    # task1：各数据集独立黑名单
    task1_tasks = []   # (h5_path, depth_key, fish_key)
    for cfg in TASK1_CONFIGS:
        found = sorted(Path(cfg["root"]).rglob("data.hdf5"))
        bl    = cfg["blacklist"]
        valid = [(f, cfg["depth_key"], cfg["fish_key"])
                 for i, f in enumerate(found) if i not in bl]
        print(f"  task1 [{cfg['name']}]: {len(found)} eps, 剔除 {len(bl)}, 保留 {len(valid)}")
        task1_tasks += valid
    n_task1 = len(task1_tasks)

    # 预扫描 task1 帧数
    print("预扫描帧数...")
    task1_frame_counts = [_get_frame_count(p) for p, _, _ in task1_tasks]
    print(f"  task1: {n_task1} eps, {sum(task1_frame_counts)} 帧")

    # 预扫描 task2 全量帧数
    task2_all = sorted(TASK2_ROOT.rglob("data.hdf5"))
    task2_all_tasks = [(f, TASK2_DEPTH_KEY, TASK2_FISH_KEY) for f in task2_all]
    task2_frame_counts = [_get_frame_count(f) for f in task2_all]
    print(f"  task2: {len(task2_all)} eps, {sum(task2_frame_counts)} 帧")

    # 动态帧数均衡交叉排列：
    # 每加一个 task1，持续追加 task2 直到 task2 累计帧数追上 task1，
    # 自然形成 1:N 的交叉（N 由各 episode 实际帧数决定）
    all_tasks = []
    t1_cum = 0
    t2_cum = 0
    t2_idx = 0
    for t1_item, t1_n in zip(task1_tasks, task1_frame_counts):
        all_tasks.append(t1_item)
        t1_cum += t1_n
        while t2_idx < len(task2_all_tasks) and t2_cum < t1_cum:
            all_tasks.append(task2_all_tasks[t2_idx])
            t2_cum += task2_frame_counts[t2_idx]
            t2_idx += 1
        if t2_idx >= len(task2_all_tasks):
            break

    total    = len(all_tasks)
    n_task1_used = sum(1 for item in all_tasks if item[1] != TASK2_DEPTH_KEY or
                       Path(item[0]).parts[-3] != TASK2_ROOT.name)
    n_task2_used = t2_idx
    print(f"\n动态交叉结果: task1={total - n_task2_used} eps ({t1_cum} 帧)  "
          f"task2={n_task2_used} eps ({t2_cum} 帧)  总计={total} eps")
    print(f"解码 {NUM_WORKERS} 进程 / 编码 {ENCODER_THREADS} 线程，在途窗口 {MAX_INFLIGHT}\n")

    if OUTPUT_DIR.exists():
        print(f"清理旧目录: {OUTPUT_DIR}")
        shutil.rmtree(OUTPUT_DIR)

    features = {
        "observation.images.pika_depth_l": {"dtype": "video", "shape": (3, TARGET_H, TARGET_W),
                                             "names": ["channels", "height", "width"]},
        "observation.images.pika_fish_l":  {"dtype": "video", "shape": (3, TARGET_H, TARGET_W),
                                             "names": ["channels", "height", "width"]},
        "observation.state": {"dtype": "float32", "shape": (8,)},
        "action":            {"dtype": "float32", "shape": (8,)},
    }
    create_kwargs = dict(repo_id=REPO_ID, fps=NEW_FPS, features=features,
                         root=OUTPUT_DIR, use_videos=True)
    try:
        dataset = LeRobotDataset.create(
            **create_kwargs,
            batch_encoding_size=1,
            metadata_buffer_size=50,
            streaming_encoding=True,
            encoder_threads=ENCODER_THREADS,
            encoder_queue_maxsize=200,
        )
    except TypeError as e:
        print(f"[warn] 流式编码参数不被支持，回退默认: {e}")
        dataset = LeRobotDataset.create(**create_kwargs)

    next_write = 0
    submit_ptr = 0
    inflight   = {}

    with ProcessPoolExecutor(max_workers=NUM_WORKERS, initializer=_init_worker,
                             mp_context=mp.get_context("spawn")) as ex, \
         tqdm(total=total, desc="转换") as pbar:
        while next_write < total:
            while submit_ptr < total and len(inflight) < MAX_INFLIGHT:
                inflight[submit_ptr] = ex.submit(process_single_episode, all_tasks[submit_ptr])
                submit_ptr += 1

            fut = inflight.pop(next_write)
            try:
                frames, log = fut.result()
                for fr in frames:
                    dataset.add_frame({
                        "observation.images.pika_depth_l": to_tensor(fr["depth"]),
                        "observation.images.pika_fish_l":  to_tensor(fr["fish"]),
                        "observation.state": torch.from_numpy(fr["state"]),
                        "action":            torch.from_numpy(fr["action"]),
                        "task":              fr["task"],
                    })
                dataset.save_episode()
                pbar.set_postfix_str(log[-60:])
            except Exception as e:
                print(f"\n[跳过 ep{next_write}] {all_tasks[next_write][0]}  错误: {e}")
            finally:
                del fut
                next_write += 1
                pbar.update(1)

    dataset.finalize()
    print(f"\n转换完成！总计 {total} eps（task1={total - n_task2_used}  task2={n_task2_used}）")
    print(f"task1 帧数: {t1_cum}  task2 帧数: {t2_cum}")
    print(f"输出: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
