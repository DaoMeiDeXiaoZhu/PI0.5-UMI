"""Local model worker. It has no ROS publishers and never imports the arm SDK."""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import zmq


def load_rtc_policy(config):
    """Reuse the project's RTC loader without starting its ZMQ server/threads."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import policy_server as existing

    if config.get('inference_mode') != 'rtc':
        raise ValueError('This DAgger worker requires inference_mode=rtc')
    rtc = config['rtc']
    existing.CHECKPOINT = config['checkpoint']
    existing.RTC_ENABLED = True
    existing.FPS = config['fps']
    existing.EXECUTION_HORIZON = rtc['execution_horizon']
    existing.MAX_GUIDANCE_WEIGHT = rtc['max_guidance_weight']
    existing.PREFIX_ATTENTION_SCHEDULE = existing.RTCAttentionSchedule[rtc['prefix_attention_schedule']]
    existing.EXP_SCHEDULE_SHARPNESS = rtc['exp_schedule_sharpness']
    existing.NUM_INFERENCE_STEPS = rtc['num_inference_steps']
    policy, pre, post, keys = existing.load_model()
    policy._dagger_rtc_base_horizon = rtc['execution_horizon']
    if not 0 <= rtc['queue_threshold'] < policy.config.chunk_size:
        raise ValueError('RTC queue_threshold must be below the model chunk_size')
    if not 1 <= rtc['execution_horizon'] <= policy.config.chunk_size:
        raise ValueError('Invalid RTC execution_horizon')
    return policy, pre, post, keys


def predict_rtc(policy, pre, post, keys, request, images):
    """Guide against normalized raw leftovers; return raw and execution spaces."""
    import torch

    context = request.get('rtc') or {}
    previous = context.get('previous_raw')
    prefix = None
    device = policy.config.device
    if previous:
        raw = np.asarray(previous, dtype=np.float32)
        if (raw.ndim != 2 or raw.shape[1] != 8 or not np.isfinite(raw).all()
                or not 1 <= len(raw) <= policy.config.chunk_size):
            raise ValueError('Invalid RTC leftover prefix')
        prefix = torch.as_tensor(raw, device=device)
    delay = context.get('inference_delay', 0)
    if not isinstance(delay, int) or isinstance(delay, bool) or delay < 0:
        raise ValueError('Invalid RTC delay estimate')
    delay = min(delay, len(prefix)) if prefix is not None else 0
    rtc_config = policy.config.rtc_config
    base_horizon = getattr(policy, '_dagger_rtc_base_horizon', rtc_config.execution_horizon)
    policy._dagger_rtc_base_horizon = base_horizon
    # The RTC processor interprets execution_horizon as a prefix END index.
    # Preserve all estimated in-flight steps, then blend for base_horizon steps.
    # Without this extension, delay > horizon silently leaves executed steps unguided.
    rtc_config.execution_horizon = (min(len(prefix), delay + base_horizon)
                                    if prefix is not None else base_horizon)
    state = np.asarray(request['state'], dtype=np.float32)
    if state.shape != (8,) or not np.isfinite(state).all():
        raise ValueError('Invalid observation state')
    if set(images) != set(keys):
        raise ValueError('Camera mismatch')
    batch = {'task': [request['task']],
             'observation.state': torch.from_numpy(state).unsqueeze(0).to(device)}
    for key, image in images.items():
        batch[key] = (torch.from_numpy(image).permute(2, 0, 1).float() / 255.).unsqueeze(0).to(device)
    batch = pre(batch)
    policy.reset()
    started = time.perf_counter()
    # RTC's denoiser enables autograd locally; inference_mode would break guidance.
    with torch.no_grad():
        actions = policy.predict_action_chunk(batch, inference_delay=delay,
                                               prev_chunk_left_over=prefix)
        original = actions.detach().clone()
        processed = post(actions)
    raw_result = original[0].cpu().float().numpy()
    result = processed[0].detach().cpu().float().numpy()
    print(f'[RTC] inference={time.perf_counter()-started:.3f}s '
          f'prefix={0 if prefix is None else len(prefix)} delay_estimate={delay}', flush=True)
    return {'ok': True, 'generation': request['generation'], 'rtc': True,
            'action_index_before': context.get('action_index_before', 0),
            'raw_actions': raw_result.tolist(), 'actions': result.tolist()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--address", required=True)
    parser.add_argument("--ready", required=True)
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text())
    policy, pre, post, keys = load_rtc_policy(config)
    context = zmq.Context()
    sock = context.socket(zmq.REP)
    sock.setsockopt(zmq.LINGER, 0)
    sock.bind(args.address)
    Path(args.ready).write_text(json.dumps({"checkpoint": config["checkpoint"], "cameras": sorted(keys),
                                          "inference_mode": "rtc", "chunk_size": policy.config.chunk_size}))
    print("DAGGER_MODEL_READY RTC", flush=True)
    try:
        while True:
            parts = sock.recv_multipart()
            try:
                request = json.loads(parts[0])
                if request["op"] == "ping":
                    reply = {"ok": True}
                elif request["op"] == "predict":
                    names = request["camera_keys"]
                    if len(parts) != len(names) + 1 or set(names) != keys:
                        raise ValueError("Camera packet mismatch")
                    images = {k: np.frombuffer(b, np.uint8).reshape(224, 224, 3).copy() for k, b in zip(names, parts[1:])}
                    reply = predict_rtc(policy, pre, post, keys, request, images)
                else:
                    raise ValueError("Unknown operation")
            except Exception as exc:
                import traceback
                traceback.print_exc()
                reply = {"ok": False, "error": str(exc)}
            sock.send_json(reply)
    finally:
        sock.close()
        context.term()


if __name__ == "__main__":
    main()
