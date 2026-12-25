#!/usr/bin/env python3
"""
policy_server_chunk.py  (运行于 conda lerobot 环境, Python 3.12, 无 rclpy)

职责 (Chunk 模式推理版, 配合 infer_bridge_node_chunk.py 使用):
1. 加载模型 + 预/后处理器 (与 policy_server.py 共用同一套模型/数据集配置)。
2. 通过本地 ZMQ (REQ/REP) 接收来自 infer_bridge_node_chunk 的观测 (相机 + 8D 状态 + 指令)。
3. 每次请求同步跑一次完整推理 (predict_action_chunk), 经 postprocessor 反归一化后
   把整段动作 chunk 返回给 bridge; 不维护 ActionQueue、不开后台推理线程、不做 RTC 引导。
4. 令牌节奏 (发一段动作等 /chunk_done 才发下一段) 完全由 infer_bridge_node_chunk.py
   负责, 本文件只管"来一个观测就同步吐一整段动作"。

与 ROS 完全解耦: 这里不 import rclpy, 只依赖 lerobot + zmq。
配套 ROS 侧: infer_bridge_node_chunk.py。

依赖: 在 lerobot 环境里 `pip install pyzmq`
"""

import os
import sys
import pickle

import numpy as np
import torch
import zmq

# LeRobot 相关依赖
from lerobot.policies import make_policy
from lerobot.policies.factory import make_pre_post_processors
from lerobot.configs.policies import PreTrainedConfig
from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata

# ==========================================
# 核心配置参数 (与 policy_server.py 保持一致, 按需修改 checkpoint)
# ==========================================
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, '..'))

CHECKPOINT = "/home/user/models/pi05_exp4_badcase1_2_0916_040000/pretrained_model_pi05compat"
DATASET_REPO_ID = "lerobot_data624"
DATASET_ROOT = "/home/user/umidata/lerobot_data_15hz_combined_1to1"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
TASK_INSTRUCTION = "Take the rubbish from the table and place it in the garbage can"

LOCAL_TOKENIZER = "/home/user/lerobot/checkpoints/paligemma_tokenizer"

# 本地通信地址 (与 infer_bridge_node_chunk 一致)
ZMQ_ADDR = "tcp://127.0.0.1:5555"


# ── 版本无关的 numpy 编解码 (绕开 pickle 对 numpy 内部模块的依赖) ──
# bridge(numpy 1.x) 与 server(numpy 2.x) 直接 pickle 数组会因 numpy._core 不兼容而失败,
# 故只传 裸字节 + dtype + shape, 两端 np.frombuffer 重建。两个文件须保持一致。
def _enc(a):
    a = np.ascontiguousarray(a)
    return {"b": a.tobytes(), "d": str(a.dtype), "s": tuple(a.shape)}


def _dec(t):
    return np.frombuffer(t["b"], dtype=np.dtype(t["d"])).reshape(t["s"]).copy()


def load_model():
    print(f"正在加载模型: {CHECKPOINT}")
    ds_meta = LeRobotDatasetMetadata(repo_id=DATASET_REPO_ID, root=DATASET_ROOT)
    cfg = PreTrainedConfig.from_pretrained(CHECKPOINT)
    cfg.pretrained_path = CHECKPOINT

    policy = make_policy(cfg, ds_meta=ds_meta)

    preprocessor, postprocessor = make_pre_post_processors(
        policy.config,
        pretrained_path=CHECKPOINT,
        preprocessor_overrides={"tokenizer_processor": {"tokenizer_name": LOCAL_TOKENIZER}},
    )

    # 从数据集 metadata 自动检测模型需要的相机 key
    required_image_keys = {k for k in ds_meta.features if k.startswith("observation.images.")}
    print(f"模型加载成功! 设备: {DEVICE}, Chunk Size: {cfg.chunk_size}")
    print(f"模型所需相机: {sorted(required_image_keys)}")

    policy = policy.to(DEVICE)
    policy.eval()
    return policy, preprocessor, postprocessor, required_image_keys


def run_inference(policy, preprocessor, postprocessor, required_image_keys, obs):
    """
    obs: {
        "task":   str,
        "state":  np.float32[8],
        "images": {feature_key: np.uint8[H, W, 3] (RGB)},
    }
    返回: np.float64[chunk, 8]
    """
    task_str = obs.get("task", TASK_INSTRUCTION)
    print(f"[DBG] 模型收到指令 task={task_str!r}")
    batch = {
        "task": [task_str],
        "observation.state": torch.from_numpy(obs["state"]).unsqueeze(0).to(DEVICE),
    }
    for key, arr in obs["images"].items():
        if key not in required_image_keys:
            continue  # 跳过模型不需要的相机
        # uint8 [H,W,3] -> float [3,H,W] 归一化到 [0,1]
        tensor_img = torch.from_numpy(arr).permute(2, 0, 1).float() / 255.0
        batch[key] = tensor_img.unsqueeze(0).to(DEVICE)

    # 预处理 (Tokenizer / Normalize 等)
    batch = preprocessor(batch)

    with torch.no_grad():
        pred_chunk = policy.predict_action_chunk(batch)

    # 关键: 必须经过 postprocessor 做反归一化 (+ 相对动作还原)
    pred_chunk = postprocessor(pred_chunk)

    chunk_np = pred_chunk[0].cpu().float().numpy().astype(np.float64)
    print(f"[DBG] action[0] pos={chunk_np[0,:3].round(4)}  grip={chunk_np[0,-1]:.4f}")
    return chunk_np


def main():
    policy, preprocessor, postprocessor, required_image_keys = load_model()

    ctx = zmq.Context()
    sock = ctx.socket(zmq.REP)
    sock.bind(ZMQ_ADDR)
    print(f"策略服务 (Chunk 模式) 已就绪, 监听 {ZMQ_ADDR}, 等待观测...")

    try:
        while True:
            raw = sock.recv()
            try:
                msg = pickle.loads(raw)
                obs = {
                    "task": msg.get("task", TASK_INSTRUCTION),
                    "state": _dec(msg["state"]),
                    "images": {k: _dec(v) for k, v in msg["images"].items()},
                }
                action = run_inference(policy, preprocessor, postprocessor, required_image_keys, obs)
                sock.send(pickle.dumps({"ok": True, "action": _enc(action)}))
            except Exception as e:
                # REP 必须对每个 recv 回复, 否则状态机卡死
                print(f"推理失败: {e}", file=sys.stderr)
                sock.send(pickle.dumps({"ok": False, "error": str(e)}))
    except KeyboardInterrupt:
        print("收到终止信号, 关闭策略服务...")
    finally:
        sock.close(0)
        ctx.term()


if __name__ == "__main__":
    main()
