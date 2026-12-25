"""Read both recoverable legacy journals and compact HDF5 episodes."""
import json
from pathlib import Path

import h5py


def hdf5_only(episode):
    path = Path(episode)/'data.hdf5'
    if not path.is_file():
        return False
    with h5py.File(path, 'r') as data:
        return bool(data.attrs.get('hdf5_only', False))


def load_metadata(episode):
    episode = Path(episode)
    sidecar = episode/'episode.json'
    if sidecar.is_file() and not hdf5_only(episode):
        return json.loads(sidecar.read_text())
    with h5py.File(episode/'data.hdf5', 'r') as data:
        return json.loads(data['dagger/metadata_json'][:].tobytes().decode('utf-8'))


def episode_paths(source):
    """Find both journal episodes and completed single-HDF5 episodes."""
    source = Path(source)
    paths = {p.parent for p in source.rglob('episode.json')}
    for path in source.rglob('data.hdf5'):
        if path.parent in paths:
            continue
        try:
            with h5py.File(path, 'r') as data:
                if 'dagger/metadata_json' in data:
                    paths.add(path.parent)
        except OSError as exc:
            raise ValueError(f'无法读取HDF5：{path}；旧普通采集格式或损坏文件不能直接作为DAgger导出源') from exc
    return sorted(paths)


def journal_bytes(episode, name='frames.jsonl'):
    episode = Path(episode)
    path = episode / name
    if path.is_file():
        return path.read_bytes()
    key = {'frames.jsonl': 'frames_jsonl', 'events.jsonl': 'events_jsonl'}[name]
    with h5py.File(episode / 'data.hdf5', 'r') as data:
        return data['dagger/' + key][:].tobytes()


def load_rows(episode):
    return [json.loads(line) for line in journal_bytes(episode).decode('utf-8').splitlines()]


def load_events(episode):
    return [json.loads(line) for line in journal_bytes(episode, 'events.jsonl').decode('utf-8').splitlines()]
