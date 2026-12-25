"""Explicit task-result annotation; independent from B and expert-segment review."""
import argparse
import json
from pathlib import Path
import time

from episode_storage import rebuild_index, save_metadata
from episode_io import load_metadata


def annotate(episode, result, reason=''):
    episode = Path(episode)
    meta = load_metadata(episode)
    if not meta.get('complete') or not meta.get('frames', 0) or not (episode/'data.hdf5').is_file():
        raise ValueError('Only complete nonempty saved episodes can receive a task label')
    if result not in ('success', 'failure', 'timeout', 'aborted', 'sensor_fault', 'safety_stop'):
        raise ValueError('Unknown task result')
    meta.update(outcome=result, outcome_confirmed=True,
                outcome_annotation={'source': 'explicit_operator_annotation', 'reason': reason, 'time_unix': time.time()})
    save_metadata(episode, meta)
    if meta.get('write_dataset_index', True):
        rebuild_index(episode.parent)
    return meta


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('episode', type=Path)
    parser.add_argument('--result', required=True, choices=['success', 'failure', 'timeout', 'aborted', 'sensor_fault', 'safety_stop'])
    parser.add_argument('--reason', default='')
    args = parser.parse_args()
    result = annotate(args.episode, args.result, args.reason)
    print(f'结果已确认：{result["outcome"]}；索引已更新。人工片段审核状态保持不变。')
