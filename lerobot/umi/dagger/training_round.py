"""Prepare an immutable DAgger round: base + all corrections, grouped holdout, sampling.

Plan is read-only. Build copies/splits datasets into a NEW round directory and
emits a training command; it never starts a robot or replaces a checkpoint.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import shlex
import subprocess
import sys

CONTRACT = 'original_teleop_next_frame_v1'


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def feature_signature(info):
    return {k: (v['dtype'], tuple(v['shape']), v.get('names'))
            for k, v in info['features'].items()}


def make_plan(spec):
    sources = spec['sources']
    if not sources or sources[0]['role'] != 'base' or not any(s['role'] == 'correction' for s in sources):
        raise ValueError('Need original demonstrations followed by one or more correction datasets')
    if not 0 < spec.get('validation_fraction', .2) < 1:
        raise ValueError('validation_fraction must lie between zero and one')
    checkpoint = Path(spec['checkpoint']).resolve()
    model = json.loads((checkpoint / 'config.json').read_text())
    if model.get('type') != 'pi05':
        raise ValueError('This round workflow expects the current pi05 policy')
    expected = {**model['input_features'], **model['output_features']}
    result, seen_roots, seen_frames = [], set(), set()
    reference = None
    for source in sources:
        root = Path(source['root']).resolve()
        if root in seen_roots:
            raise ValueError('Duplicate source dataset')
        seen_roots.add(root)
        info = json.loads((root / 'meta/info.json').read_text())
        if not str(info['codebase_version']).startswith('v3.'):
            raise ValueError('Convert datasets to LeRobot v3 before preparing a round')
        if source.get('contract') != CONTRACT:
            raise ValueError('Every source must explicitly declare the verified observation/action contract')
        if source['role'] not in ('base', 'correction'):
            raise ValueError('Unknown source role')
        if not math.isfinite(source['mass']) or source['mass'] <= 0:
            raise ValueError('Source sampling masses must be positive and finite')
        if info['fps'] != spec['fps']:
            raise ValueError('Different action time scales: do not relabel fps; reconvert raw trajectories')
        for key, feature in expected.items():
            if tuple(info['features'].get(key, {}).get('shape', ())) != tuple(feature['shape']):
                raise ValueError(f'Checkpoint feature mismatch: {key}')
        signature = (info['robot_type'], feature_signature(info))
        if reference is not None and signature != reference:
            raise ValueError('Source robot types or features differ; reconcile source conversion first')
        reference = signature
        count = info['total_episodes']
        provenance_path = root / 'correction_provenance.json'
        provenance = None
        if source['role'] == 'correction':
            provenance = json.loads(provenance_path.read_text())
            if (not provenance.get('complete') or provenance.get('training_contract') != CONTRACT
                    or provenance.get('review') != 'explicit frame-range review, independent of task outcome'
                    or len(provenance['episodes']) != count):
                raise ValueError('Correction dataset lacks complete reviewed provenance; re-export it')
        splits = {'train': [], 'validation': []}
        for index in range(count):
            if provenance:
                episode = provenance['episodes'][index]
                group = str(Path(episode['source_episode']).resolve())
                for frame in episode['source_frame_indices']:
                    key = (group, frame)
                    if key in seen_frames:
                        raise ValueError('Overlapping correction frames across rounds')
                    seen_frames.add(key)
            else:
                # Optional stable group IDs let base exports share split identity
                # with their original episodes instead of using dataset paths.
                group = source.get('episode_groups', {}).get(str(index), f'{root}#{index}')
            value = int(hashlib.sha256((str(spec.get('split_seed', 1000)) + ':' + group).encode()).hexdigest(), 16)
            split = 'validation' if value / 2**256 < spec.get('validation_fraction', .2) else 'train'
            splits[split].append(index)
        if not splits['train']:
            raise ValueError(f'Source has no training episodes after stable split: {root}')
        result.append({**source, 'root': str(root), 'info_sha256': file_hash(root / 'meta/info.json'),
                       'provenance_sha256': file_hash(provenance_path) if provenance else None,
                       'splits': splits})
    if not any(s['splits']['validation'] for s in result):
        raise ValueError('No held-out episode groups; collect more data or explicitly choose a split seed')
    return {'schema': 'dagger_round_v1', 'checkpoint': str(checkpoint),
            'checkpoint_config_sha256': file_hash(checkpoint / 'config.json'),
            'fps': spec['fps'], 'seed': spec.get('split_seed', 1000), 'sources': result,
            'training': {'steps': spec.get('steps', 5000), 'batch_size': spec.get('batch_size', 4)}}


def build(spec, output):
    plan = make_plan(spec)
    if output.exists():
        raise FileExistsError(f'Round output already exists: {output}')
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.datasets.dataset_tools import split_dataset
    from lerobot.datasets.aggregate import aggregate_datasets

    output.mkdir(parents=True)
    output = output.resolve()
    # A missing COMPLETE marker means an interrupted build must not be trained.
    (output / 'round_plan.json').write_text(json.dumps(plan, ensure_ascii=False, indent=2) + '\n')
    parts = {'train': [], 'validation': []}
    groups, cursor = [], 0
    for index, source in enumerate(plan['sources']):
        root = Path(source['root'])
        if file_hash(root / 'meta/info.json') != source['info_sha256']:
            raise ValueError('Source changed after planning')
        dataset = LeRobotDataset(f'local/source_{index}', root=root, video_backend='pyav')
        split = split_dataset(dataset, {k: v for k, v in source['splits'].items() if v},
                              output_dir=output / 'sources' / str(index))
        for name, data in split.items():
            parts[name].append(data)
        length = split['train'].num_frames
        groups.append({'start': cursor, 'end': cursor + length, 'mass': source['mass'],
                       'source': source['root']})
        cursor += length
    for name, datasets in parts.items():
        aggregate_datasets([d.repo_id for d in datasets], f'local/dagger_{name}',
                           roots=[d.root for d in datasets], aggr_root=output / name)
    weights = {'num_frames': cursor, 'groups': groups,
               'info_sha256': file_hash(output / 'train/meta/info.json')}
    (output / 'sampling_groups.json').write_text(json.dumps(weights, indent=2) + '\n')
    command = [sys.executable, '-m', 'lerobot.scripts.lerobot_train',
               f'--policy.path={plan["checkpoint"]}', '--policy.push_to_hub=false',
               '--dataset.repo_id=local/dagger_train', f'--dataset.root={output / "train"}',
               '--dataset.video_backend=pyav',
               f'--dataset.sampling_groups={output / "sampling_groups.json"}',
               f'--output_dir={output / "training"}', f'--steps={plan["training"]["steps"]}',
               f'--batch_size={plan["training"]["batch_size"]}', f'--seed={plan["seed"]}',
               '--wandb.enable=false']
    (output / 'train_command.json').write_text(json.dumps(command, indent=2) + '\n')
    (output / 'COMPLETE').write_text('prepared; validation data excluded from training and normalization\n')
    return command


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--spec', type=Path, required=True)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--build', action='store_true')
    parser.add_argument('--train', action='store_true', help='Build and then start the generated offline training job')
    args = parser.parse_args()
    spec = json.loads(args.spec.read_text())
    if args.build or args.train:
        if args.output is None:
            parser.error('--output required for build/train')
        command = build(spec, args.output)
        print(shlex.join(command), flush=True)
        if args.train:
            subprocess.run(command, check=True)
    else:
        print(json.dumps(make_plan(spec), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
