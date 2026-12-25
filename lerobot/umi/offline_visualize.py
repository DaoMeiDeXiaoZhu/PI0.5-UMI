#!/usr/bin/env python3
"""
offline_visualize.py
离线测试模型推理效果：用采集的 HDF5 episode 模拟真实推理流程，
对比预测动作与真实动作，输出可视化图片。

运行:
    conda activate lerobot
    python umi/offline_visualize.py --episode 0 --output result.png
"""

import os, sys, argparse, tempfile
import numpy as np
import h5py, cv2, base64, torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from pathlib import Path
from scipy.spatial.transform import Rotation as R

from lerobot.policies import make_policy
from lerobot.policies.factory import make_pre_post_processors
from lerobot.configs.policies import PreTrainedConfig
from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata

# ── 配置（与 policy_server.py 保持一致）──────────────────────────────
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, '..'))

CHECKPOINT       = os.path.join(_ROOT, "outputs/pi05_finetune_expert_data683/checkpoints/030000/pretrained_model")
DATASET_REPO_ID  = "lerobot_data682"
DATASET_ROOT     = "/home/user/lerobot/umi/pika_pickup/lerobot_data_delta"
HDF5_DIR         = "/home/user/lerobot/umi/pika_pickup"
LOCAL_TOKENIZER  = "/home/user/lerobot/checkpoints/paligemma_tokenizer"
TASK_INSTRUCTION = "Take the item from the table and place it in the basket"
DEVICE           = "cuda" if torch.cuda.is_available() else "cpu"
TARGET_W, TARGET_H = 224, 224
EXEC_HORIZON     = 30   # 每次执行的步数，与 arm_control_node 的 POINTS_PER_MSG 一致

ACTION_LABELS = ['tx(m)', 'ty(m)', 'tz(m)', 'qx', 'qy', 'qz', 'qw', 'gripper']


# ── 数据处理（与 hdf5_to_parquet_v2.py 完全一致）────────────────────
def get_transform_matrix(eef_pos):
    T = np.eye(4)
    T[:3, :3] = R.from_euler('xyz', eef_pos[3:6]).as_matrix()
    T[:3, 3]  = eef_pos[0:3]
    return T

def get_state_8d(eef_pose, T_t0_inv):
    T_curr  = get_transform_matrix(eef_pose)
    T_rel   = T_t0_inv @ T_curr
    pos     = T_rel[:3, 3]
    quat    = R.from_matrix(T_rel[:3, :3]).as_quat()
    if quat[3] < 0: quat = -quat
    return np.concatenate([pos, quat, [eef_pose[6]]]).astype(np.float32)

def get_action_8d(eef_cur, eef_next):
    T_cur   = get_transform_matrix(eef_cur)
    T_nxt   = get_transform_matrix(eef_next)
    T_delta = np.linalg.inv(T_cur) @ T_nxt
    pos     = T_delta[:3, 3]
    quat    = R.from_matrix(T_delta[:3, :3]).as_quat()
    if quat[3] < 0: quat = -quat
    return np.concatenate([pos, quat, [eef_next[6]]]).astype(np.float32)

def load_video_frames(f, key):
    b64 = f[key][()]
    if isinstance(b64, bytes): b64 = b64.decode('utf-8')
    tmp = tempfile.NamedTemporaryFile(suffix='.mp4', delete=False)
    tmp.write(base64.b64decode(b64)); tmp.close()
    cap, frames = cv2.VideoCapture(tmp.name), []
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break
        frame = cv2.resize(frame, (TARGET_W, TARGET_H), interpolation=cv2.INTER_AREA)
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    cap.release(); os.remove(tmp.name)
    return frames


# ── 模型推理 ─────────────────────────────────────────────────────────
def load_model():
    print(f"加载模型: {CHECKPOINT}")
    ds_meta = LeRobotDatasetMetadata(repo_id=DATASET_REPO_ID, root=DATASET_ROOT)
    cfg = PreTrainedConfig.from_pretrained(CHECKPOINT)
    cfg.pretrained_path = CHECKPOINT
    policy = make_policy(cfg, ds_meta=ds_meta)
    pre, post = make_pre_post_processors(
        cfg, pretrained_path=CHECKPOINT,
        preprocessor_overrides={"tokenizer_processor": {"tokenizer_name": LOCAL_TOKENIZER}},
    )
    policy = policy.to(DEVICE).eval()
    print(f"加载完成  device={DEVICE}  chunk_size={cfg.chunk_size}")
    return policy, pre, post

def infer(policy, pre, post, state_8d, imgs):
    batch = {"task": [TASK_INSTRUCTION],
             "observation.state": torch.from_numpy(state_8d).unsqueeze(0).to(DEVICE)}
    for k, arr in imgs.items():
        batch[k] = torch.from_numpy(arr).permute(2,0,1).float().div(255).unsqueeze(0).to(DEVICE)
    batch = pre(batch)
    with torch.no_grad():
        chunk = policy.predict_action_chunk(batch)
    return post(chunk)[0].cpu().float().numpy()   # [chunk_size, 8]


# ── 主流程 ────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--episode', type=int, default=0,
                        help='HDF5 episode 索引（按目录排序）')
    parser.add_argument('--output',  type=str, default='inference_vis.png')
    args = parser.parse_args()

    h5_files = sorted(Path(HDF5_DIR).rglob("data.hdf5"))
    h5_path  = h5_files[args.episode]
    print(f"Episode {args.episode}: {h5_path}")

    policy, pre, post = load_model()

    print("读取 HDF5 数据...")
    with h5py.File(h5_path, 'r') as f:
        eef_poses     = f['eef_pose'][:]
        center_frames = load_video_frames(f, 'cameraColor/435CenterCamera')
        depth_frames  = load_video_frames(f, 'cameraColor/pikaDepthCamera_l')
        fish_frames   = load_video_frames(f, 'cameraColor/pikaFisheyeCamera_l')

    N       = len(eef_poses) - 1
    T_t0_inv = np.linalg.inv(get_transform_matrix(eef_poses[0]))

    gt_states  = np.array([get_state_8d(eef_poses[i], T_t0_inv) for i in range(N)])
    gt_actions = np.array([get_action_8d(eef_poses[i], eef_poses[i+1]) for i in range(N)])

    # 模拟 chunk-by-chunk 推理
    pred_actions = np.full_like(gt_actions, np.nan)
    infer_steps  = list(range(0, N, EXEC_HORIZON))
    print(f"共 {N} 帧，推理 {len(infer_steps)} 次（每 {EXEC_HORIZON} 步一次）...")

    for step in infer_steps:
        imgs = {
            'observation.images.center':       center_frames[step],
            'observation.images.pika_depth_l': depth_frames[step],
            'observation.images.pika_fish_l':  fish_frames[step],
        }
        chunk = infer(policy, pre, post, gt_states[step], imgs)[:EXEC_HORIZON]
        end   = min(step + len(chunk), N)
        pred_actions[step:end] = chunk[:end - step]

    # ── 可视化 ──────────────────────────────────────────────────────
    snap = infer_steps[len(infer_steps) // 3]   # 截图取前1/3处的推理时刻
    t    = np.arange(N)

    fig = plt.figure(figsize=(22, 14))
    fig.suptitle(f"Episode {args.episode} ({h5_path.parent.name})  "
                 f"离线推理对比  [蓝=GT  红=Pred]", fontsize=13, y=0.98)
    gs  = GridSpec(3, 4, figure=fig, hspace=0.45, wspace=0.35,
                   top=0.93, bottom=0.05, left=0.05, right=0.97)

    # 第0行：3路相机图像
    for col, (frames, name) in enumerate(zip(
        [center_frames, depth_frames, fish_frames],
        ['center', 'pika_depth_l', 'pika_fish_l']
    )):
        ax = fig.add_subplot(gs[0, col])
        ax.imshow(frames[snap])
        ax.set_title(f"{name}  @frame {snap}", fontsize=9)
        ax.axis('off')

    # gs[0,3]: 简要统计
    ax_info = fig.add_subplot(gs[0, 3])
    mae = np.nanmean(np.abs(pred_actions - gt_actions), axis=0)
    info_lines = ["Action MAE (pred vs GT)"] + \
                 [f"  {lb:10s} {v:.5f}" for lb, v in zip(ACTION_LABELS, mae)]
    ax_info.text(0.05, 0.95, "\n".join(info_lines),
                 transform=ax_info.transAxes, fontsize=8,
                 va='top', family='monospace')
    ax_info.axis('off')

    # 第1-2行：8维 action 时序对比
    for i, lb in enumerate(ACTION_LABELS):
        ax = fig.add_subplot(gs[1 + i // 4, i % 4])
        ax.plot(t, gt_actions[:, i],   color='steelblue', lw=0.8, label='GT')
        ax.plot(t, pred_actions[:, i], color='tomato',    lw=0.8, alpha=0.85, label='Pred')
        for s in infer_steps:
            ax.axvline(s, color='gray', lw=0.3, alpha=0.4)
        ax.set_title(lb, fontsize=9)
        ax.set_xlabel('frame', fontsize=7)
        ax.tick_params(labelsize=7)
        if i == 0:
            ax.legend(fontsize=7, loc='upper right')

    plt.savefig(args.output, dpi=150)
    print(f"已保存: {args.output}")


if __name__ == '__main__':
    main()
