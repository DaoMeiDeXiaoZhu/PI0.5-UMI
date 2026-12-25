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

# ================= 配置参数 =================
TARGET_W, TARGET_H = 224, 224
ACTION_STRIDE = 5  # 降采样步长（原 30Hz -> 新 6Hz）
ORIGINAL_FPS = 30
NEW_FPS = ORIGINAL_FPS // ACTION_STRIDE

BLACKLIST_EPISODES = {
    84, 109, 55, 121, 110, 26,
    125, 85, 44, 62, 122, 21, 48, 138, 8, 198,
    57, 35, 211, 86, 46, 119, 68, 45, 205, 191,
    51, 79, 14, 74,
}

# ================= 辅助函数 =================
def get_transform_matrix(eef_pos, seq='xyz', degrees=False):
    r = R.from_euler(seq, eef_pos[3:6], degrees=degrees)
    transform_matrix = np.eye(4)
    transform_matrix[:3, :3] = r.as_matrix()
    transform_matrix[:3, 3] = eef_pos[0:3]
    return transform_matrix

def get_absolute_pose_10d(eef_pose_current, T_t0_inv):
    """
    [State 定义: 10D 绝对位姿]
    提取相对于 t0 的绝对位姿：[平移(3), 6D旋转(6), 夹爪(1)]
    """
    T_curr = get_transform_matrix(eef_pose_current)
    T_rel  = T_t0_inv @ T_curr

    pos = T_rel[:3, 3]
    rot_matrix = T_rel[:3, :3]
    # 取旋转矩阵的前两列组成 6D 向量 (无跳变，无需额外处理)
    rot_6d = np.concatenate([rot_matrix[:, 0], rot_matrix[:, 1]])

    gripper = np.array([eef_pose_current[6]])
    return np.concatenate([pos, rot_6d, gripper]).astype(np.float32)

def get_relative_action_10d(eef_pose_current, eef_pose_future):
    """
    [Action 定义: 10D 相对增量]
    计算当前帧 i 到 i+5 帧的局部相对增量：[平移增量(3), 6D旋转增量(6), future夹爪绝对值(1)]
    """
    T_curr   = get_transform_matrix(eef_pose_current)
    T_future = get_transform_matrix(eef_pose_future)
    T_delta  = np.linalg.inv(T_curr) @ T_future

    action_pos = T_delta[:3, 3]
    rot_matrix = T_delta[:3, :3]
    # 同样取相对旋转矩阵的前两列作为 6D 增量
    action_rot_6d = np.concatenate([rot_matrix[:, 0], rot_matrix[:, 1]])

    gripper = np.array([eef_pose_future[6]])
    return np.concatenate([action_pos, action_rot_6d, gripper]).astype(np.float32)

def get_video_frames(f, key, target_size=(TARGET_W, TARGET_H)):
    video_b64 = f[key][()]
    if isinstance(video_b64, bytes):
        video_b64 = video_b64.decode('utf-8')
    video_binary = base64.b64decode(video_b64)

    temp_video = tempfile.NamedTemporaryFile(suffix='.mp4', delete=False)
    temp_video.write(video_binary)
    temp_video_path = temp_video.name
    temp_video.close()

    cap = cv2.VideoCapture(temp_video_path)
    frames = []
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        frame_resized = cv2.resize(frame, target_size, interpolation=cv2.INTER_AREA)
        frames.append(cv2.cvtColor(frame_resized, cv2.COLOR_BGR2RGB))
    cap.release()
    if os.path.exists(temp_video_path):
        os.remove(temp_video_path)
    return frames

def get_safe_val(h5_file, path, index=None):
    if path not in h5_file:
        return None
    data_item = h5_file[path]
    if data_item.shape == ():
        val = data_item[()]
    else:
        val = data_item[min(index, data_item.shape[0] - 1)] if index is not None else data_item[:]
    if isinstance(val, bytes):
        val = val.decode('utf-8')
    return val

def to_tensor(img_np):
    return torch.from_numpy(img_np).permute(2, 0, 1).to(torch.uint8).contiguous()

# ================= 主转换逻辑 =================
def convert_h5_to_lerobot(root_dir, repo_id):
    root_path = Path(root_dir)
    h5_files  = sorted(list(root_path.rglob("data.hdf5")))

    if not h5_files:
        print(f"未在 {root_dir} 找到任何 data.hdf5 文件")
        return

    h5_files = [f for i, f in enumerate(h5_files) if i not in BLACKLIST_EPISODES]
    print(f"过滤黑名单后剩余 {len(h5_files)} 个 episode")

    custom_root = Path(root_dir) / repo_id
    if custom_root.exists():
        print(f"清理旧数据目录: {custom_root}")
        shutil.rmtree(custom_root)

    # 特征维度更新为 10
    features = {
        "observation.images.pika_depth_l": {"dtype": "video", "shape": (3, TARGET_H, TARGET_W), "names": ["channels", "height", "width"]},
        "observation.images.pika_fish_l":  {"dtype": "video", "shape": (3, TARGET_H, TARGET_W), "names": ["channels", "height", "width"]},
        "observation.state": {"dtype": "float32", "shape": (10,)},
        "action":            {"dtype": "float32", "shape": (10,)},
    }

    dataset = LeRobotDataset.create(
        repo_id=repo_id,
        fps=NEW_FPS,  # 设置为降采样后的 6Hz
        features=features,
        root=custom_root,
        use_videos=True
    )

    for ep_idx, h5_path in enumerate(h5_files):
        print(f"\n正在处理 Episode {ep_idx+1}/{len(h5_files)}: {h5_path}")
        f = h5py.File(h5_path, 'r')

        depth_l_frames = get_video_frames(f, 'cameraColor/pikaDepthCamera_l')
        fish_l_frames  = get_video_frames(f, 'cameraColor/pikaFisheyeCamera_l')

        num_frames = f['eef_pose'].shape[0]
        raw_instr  = get_safe_val(f, 'language_instruction', 0) or get_safe_val(f, 'instruction', 0)
        instruction = str(raw_instr) if raw_instr is not None else "robot task"

        # 基准坐标系 t0
        T_t0_inv = np.linalg.inv(get_transform_matrix(f['eef_pose'][0]))
        
        # 截断最后几帧，防止获取 future 动作时越界
        for i in tqdm(range(0, num_frames - ACTION_STRIDE, ACTION_STRIDE), desc=f"Ep {ep_idx}"):
            
            img_idx = min(i, len(depth_l_frames) - 1)
            
            # State: 相对于 t0 的绝对 10D 位姿
            state_10d = get_absolute_pose_10d(f['eef_pose'][i], T_t0_inv)
            
            # Action: 当前帧 i 到 i+5 帧的局部相对 10D 增量
            action_10d = get_relative_action_10d(f['eef_pose'][i], f['eef_pose'][i + ACTION_STRIDE])
            
            payload = {
                "observation.images.pika_depth_l": to_tensor(depth_l_frames[img_idx]),
                "observation.images.pika_fish_l":  to_tensor(fish_l_frames[img_idx]),
                "observation.state": torch.from_numpy(state_10d),
                "action":            torch.from_numpy(action_10d), 
                "task": instruction,
            }
            dataset.add_frame(payload)

        dataset.save_episode()
        f.close()

    dataset.finalize()
    print(f"\n✅ 所有数据转换成功! 共 {len(h5_files)} 个 episodes")
    print(f"✅ 数据已存至: {custom_root}")

if __name__ == "__main__":
    fold_path = '/home/wenji/pika_data/pika_pickup'
    repo_id   = 'lerobot_data_stride5_6hz_relative_6d' 
    
    convert_h5_to_lerobot(
        root_dir=fold_path,
        repo_id=repo_id,
    )
