"""
Step 1: 从数据集取一段轨迹，逐帧推理，保存 GT 轨迹和预测轨迹到 .npz。

用法:
    uv run --extra dataset --extra pi python tools/infer_trajectory.py \
        [--episode 0] [--step 5] [--out /tmp/traj.npz]
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

CHECKPOINT = "outputs/pi05_finetune_expert/checkpoints/005000/pretrained_model"
LOCAL_TOKENIZER = "/home/user/lerobot/checkpoints/paligemma_tokenizer"
DATASET_REPO_ID = "lerobot_data"
DATASET_ROOT = "dataset/lerobot_data"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--episode", type=int, default=0, help="episode index")
    p.add_argument("--step", type=int, default=5, help="sample every N frames for inference")
    p.add_argument("--out", type=str, default="/tmp/traj.npz", help="output .npz path")
    return p.parse_args()


def load_model():
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
    from lerobot.policies import make_policy, make_pre_post_processors

    print(f"[模型] 加载 {CHECKPOINT} ...")
    ds_meta = LeRobotDatasetMetadata(repo_id=DATASET_REPO_ID, root=DATASET_ROOT)
    cfg = PreTrainedConfig.from_pretrained(CHECKPOINT)
    cfg.pretrained_path = CHECKPOINT
    policy = make_policy(cfg, ds_meta=ds_meta)
    preprocessor, postprocessor = make_pre_post_processors(
        policy.config,
        pretrained_path=CHECKPOINT,
        preprocessor_overrides={"tokenizer_processor": {"tokenizer_name": LOCAL_TOKENIZER}},
    )
    policy = policy.to(DEVICE).eval()
    print(f"    设备: {DEVICE}")
    return policy, preprocessor, postprocessor


def load_episode(episode_idx: int):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    print(f"[数据] 加载 episode {episode_idx} ...")
    ds = LeRobotDataset(repo_id=DATASET_REPO_ID, root=DATASET_ROOT, episodes=[episode_idx])
    print(f"    帧数: {len(ds)}")
    return ds


def run_inference(policy, preprocessor, postprocessor, ds, step: int):
    """逐帧（每 step 帧取一次）推理，返回 GT 状态轨迹和预测 action 轨迹。"""
    indices = list(range(0, len(ds), step))
    print(f"[推理] 共 {len(indices)} 次推理（每 {step} 帧一次）...")

    gt_states = []       # [N, 14]
    pred_actions = []    # [N, chunk_size, 14]
    timestamps = []

    for i, idx in enumerate(indices):
        item = ds[idx]
        gt_states.append(item["observation.state"].numpy())
        timestamps.append(item["timestamp"].item())

        # 构建单帧 batch
        batch = {}
        for k, v in item.items():
            if isinstance(v, torch.Tensor):
                batch[k] = v.unsqueeze(0).to(DEVICE)
            else:
                batch[k] = [v]

        batch = preprocessor(batch)

        with torch.no_grad():
            chunk = policy.predict_action_chunk(batch)     # [1, chunk_size, 14]  normalized
            chunk_denorm = postprocessor(chunk[0])         # [chunk_size, 14]  original space

        pred_actions.append(chunk_denorm.cpu().float().numpy())  # [chunk_size, 14]

        if (i + 1) % 10 == 0 or i == len(indices) - 1:
            print(f"    {i+1}/{len(indices)} 帧完成", end="\r")

    print()
    return (
        np.array(gt_states),       # [N, 14]
        np.array(pred_actions),    # [N, chunk_size, 14]
        np.array(timestamps),      # [N]
        indices,
    )


def build_predicted_path(gt_states: np.ndarray, pred_actions: np.ndarray, step: int):
    """
    构建"滚动预测路径"：在每个采样帧，取模型预测的第一步 action 作为该时刻的预测位姿。
    同时也保存每个采样帧的完整预测 chunk（用于可视化扇形/束）。
    """
    # 单步预测路径：每帧取 chunk[0]
    pred_step0 = pred_actions[:, 0, :]  # [N, 14]

    # 完整 GT 路径：所有采样帧的 state
    gt_path = gt_states  # [N, 14]

    return gt_path, pred_step0, pred_actions  # 后者保留完整 chunk 供可视化


def main():
    args = parse_args()

    policy, preprocessor, postprocessor = load_model()
    ds = load_episode(args.episode)

    gt_states, pred_actions, timestamps, frame_indices = run_inference(
        policy, preprocessor, postprocessor, ds, args.step
    )

    gt_path, pred_step0, pred_chunks = build_predicted_path(gt_states, pred_actions, args.step)

    out_path = args.out
    np.savez(
        out_path,
        gt_path=gt_path,           # [N, 14] GT 状态轨迹
        pred_step0=pred_step0,     # [N, 14] 每帧单步预测
        pred_chunks=pred_chunks,   # [N, chunk_size, 14] 完整预测 chunk
        timestamps=timestamps,
        frame_indices=np.array(frame_indices),
    )
    print(f"\n[保存] {out_path}")
    print(f"    GT 轨迹:       {gt_path.shape}")
    print(f"    预测单步:      {pred_step0.shape}")
    print(f"    完整 chunks:   {pred_chunks.shape}")

    # 快速诊断：比较 GT 和预测在 XYZ 上的差距
    xyz_gt   = gt_path[:, :3]
    xyz_pred = pred_step0[:, :3]
    mae = np.abs(xyz_gt - xyz_pred).mean()
    print(f"\n    XYZ MAE (GT vs pred_step0): {mae:.4f} m")
    print(f"    GT   XYZ range: x[{xyz_gt[:,0].min():.3f}, {xyz_gt[:,0].max():.3f}]  "
          f"y[{xyz_gt[:,1].min():.3f}, {xyz_gt[:,1].max():.3f}]  "
          f"z[{xyz_gt[:,2].min():.3f}, {xyz_gt[:,2].max():.3f}]")
    print(f"    Pred XYZ range: x[{xyz_pred[:,0].min():.3f}, {xyz_pred[:,0].max():.3f}]  "
          f"y[{xyz_pred[:,1].min():.3f}, {xyz_pred[:,1].max():.3f}]  "
          f"z[{xyz_pred[:,2].min():.3f}, {xyz_pred[:,2].max():.3f}]")


if __name__ == "__main__":
    main()
