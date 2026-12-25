"""Compare checkpoints on the identical held-out observations, without hardware."""
import argparse
import gc
import json
from pathlib import Path
import time

import numpy as np

from training_round import file_hash


def action_metrics(predictions, labels):
    predicted = np.asarray(predictions, dtype=float)
    expected = np.asarray(labels, dtype=float)
    if predicted.shape != expected.shape or predicted.ndim != 2 or predicted.shape[1] != 8:
        raise ValueError('Expected paired N x 8 actions')
    if not np.isfinite(predicted).all() or not np.isfinite(expected).all():
        raise ValueError('Nonfinite action')
    p, q = predicted[:, 3:7], expected[:, 3:7]
    pn, qn = np.linalg.norm(p, axis=1), np.linalg.norm(q, axis=1)
    if np.any(pn < 1e-8) or np.any(qn < 1e-8):
        raise ValueError('Invalid action quaternion')
    dot = np.abs(np.sum((p / pn[:, None]) * (q / qn[:, None]), axis=1))
    return {'translation_rmse_m': float(np.sqrt(np.mean(np.sum((predicted[:, :3] - expected[:, :3])**2, axis=1)))),
            'rotation_mean_deg': float(np.degrees(2 * np.arccos(np.clip(dot, 0, 1))).mean()),
            'gripper_mae_rad': float(np.abs(predicted[:, 7] - expected[:, 7]).mean()),
            'samples': len(predicted)}


def evaluate(round_dir, candidate, output, samples=100):
    if output.exists():
        raise FileExistsError(output)
    if not (round_dir / 'COMPLETE').exists():
        raise ValueError('Round build is incomplete')
    import torch
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from model_worker import load_rtc_policy, predict_rtc
    plan = json.loads((round_dir / 'round_plan.json').read_text())
    dataset = LeRobotDataset('local/dagger_validation', root=round_dir / 'validation', video_backend='pyav')
    if samples < 1 or len(dataset) < 1:
        raise ValueError('Need at least one validation sample')
    indices = np.sort(np.random.default_rng(plan['seed']).choice(len(dataset), min(samples, len(dataset)), replace=False))
    records = [dataset[int(index)] for index in indices]
    labels = [row['action'].numpy() for row in records]
    config = json.loads(Path(__file__).with_name('config.json').read_text())
    results = {}
    for name, checkpoint in [('baseline', plan['checkpoint']), ('candidate', str(candidate.resolve()))]:
        config['checkpoint'] = checkpoint
        policy, pre, post, keys = load_rtc_policy(config)
        predictions, latencies = [], []
        for index, row in zip(indices, records):
            torch.manual_seed(plan['seed'] + int(index))
            images = {key: np.ascontiguousarray((row[key].numpy().transpose(1, 2, 0) * 255).clip(0, 255).astype(np.uint8))
                      for key in keys}
            request = {'task': row['task'], 'state': row['observation.state'].numpy(),
                       'generation': 0, 'rtc': {'action_index_before': 0}}
            started = time.monotonic()
            reply = predict_rtc(policy, pre, post, keys, request, images)
            latencies.append(time.monotonic() - started)
            predictions.append(reply['actions'][0])
        results[name] = {**action_metrics(predictions, labels), 'checkpoint': checkpoint,
                         'checkpoint_config_sha256': file_hash(Path(checkpoint) / 'config.json'),
                         'median_inference_seconds': float(np.median(latencies))}
        del policy, pre, post
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    report = {'schema': 'dagger_offline_comparison_v1', 'round': str(round_dir.resolve()),
              'validation_info_sha256': file_hash(round_dir / 'validation/meta/info.json'),
              'frame_indices': indices.tolist(), 'results': results,
              'limitations': 'First-action imitation error on held-out human observations. '
                             'Does not measure closed-loop success, RTC handovers or collisions. '
                             'Keep baseline until a paired physical evaluation passes.'}
    with output.open('x') as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--round', type=Path, required=True)
    parser.add_argument('--candidate', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--samples', type=int, default=100)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.round, args.candidate, args.output, args.samples), indent=2))


if __name__ == '__main__':
    main()
