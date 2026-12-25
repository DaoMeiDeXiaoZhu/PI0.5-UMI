"""Teleop-compatible rollout HDF5 with lossless embedded DAgger provenance.

Only completed episodes are finalized. Sidecars/MP4s are removed only AFTER
the replacement HDF5 has been verified and atomically published.
"""
import base64
import csv
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

import cv2
import h5py
import numpy as np

from episode_io import journal_bytes, load_rows, load_metadata, episode_paths
from teleop_format import teleop_arrays, write_teleop_fields

SCHEMA = 'umi_dagger_teleop_v2'
CAMERAS = {'pika_depth_l': 'pikaGripperDepthCamera', 'pika_fish_l': 'pikaGripperFisheyeCamera'}


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    temporary.replace(path)


def compressed_bytes(group, key, payload):
    if key in group:
        del group[key]
    group.create_dataset(key, data=np.frombuffer(payload, dtype=np.uint8), compression='gzip', compression_opts=4)


def write_labels(data, meta):
    if 'dagger/labels' in data:
        del data['dagger/labels']
    labels = data.create_group('dagger/labels')
    outcome = meta.get('outcome', 'unreviewed')
    confirmed = bool(meta.get('outcome_confirmed', False))
    valid = confirmed and meta.get('complete', False) and meta.get('frames', 0) > 0 and outcome in ('success', 'failure', 'timeout')
    labels.create_dataset('success', data=np.int8(int(outcome == 'success') if valid else -1))
    labels.create_dataset('valid', data=valid)
    labels.create_dataset('confirmed', data=confirmed)
    labels.create_dataset('outcome', data=outcome)
    labels.create_dataset('end_reason', data=meta.get('stop_reason', 'unknown'))
    labels.attrs['unknown_success_value'] = -1
    labels.attrs['note'] = 'No dense reward/terminal labels are fabricated; B ends recording, not verified task success.'


def finalize(episode):
    episode = Path(episode)
    meta = load_metadata(episode)
    if not meta.get('complete'):
        raise ValueError('Refuse to compact an incomplete episode')
    with h5py.File(episode/'data.hdf5', 'r') as original:
        if original.attrs.get('schema') == SCHEMA:
            return
    if meta.get('image_storage') != 'video':
        raise ValueError('Compact storage requires video capture; original files retained')
    rows = load_rows(episode)
    if len(rows) != meta['frames']:
        raise ValueError('Journal and metadata frame counts differ')
    frames = journal_bytes(episode)
    events = journal_bytes(episode, 'events.jsonl')
    eef, joints = (teleop_arrays(rows) if rows else
                   (np.zeros((0, 14), np.float32), np.zeros((0, 8), np.float32)))
    videos, external = {}, []
    with h5py.File(episode/'data.hdf5', 'r') as original:
        for alias in CAMERAS:
            path = episode/'videos'/f'{alias}.mp4'
            if path.is_file():
                videos[alias] = path.read_bytes()
                external.append(path)
            elif 'embedded_videos/' + alias in original:
                videos[alias] = original['embedded_videos/' + alias][:].tobytes()
            elif rows:
                raise ValueError(f'Missing camera video: {alias}')
            else:
                videos[alias] = b''
    # Validate before changing the only saved HDF5.
    with tempfile.TemporaryDirectory(prefix='dagger-storage-check-') as folder:
        for alias, payload in videos.items():
            if not rows:
                continue
            path = Path(folder)/f'{alias}.mp4'
            path.write_bytes(payload)
            capture = cv2.VideoCapture(str(path))
            count = 0
            try:
                while capture.read()[0]:
                    count += 1
            finally:
                capture.release()
            if count != len(rows):
                raise ValueError(f'Camera frame mismatch: {alias}: {count} != {len(rows)}')
    meta.update(storage_format=SCHEMA, hdf5_schema=SCHEMA,
                frame_journal='data.hdf5:/dagger/frames_jsonl',
                event_journal='data.hdf5:/dagger/events_jsonl',
                outcome_confirmed=bool(meta.get('outcome_confirmed', False)))
    temporary = episode/'data.hdf5.finalize.tmp'
    if temporary.exists():
        raise FileExistsError(temporary)
    shutil.copy2(episode/'data.hdf5', temporary)
    try:
        with h5py.File(temporary, 'a') as data:
            native = data.create_group('dagger/trace')
            for name in list(data.keys()):
                if name == 'dagger':
                    continue
                if name == 'embedded_videos':
                    del data[name]  # Same MP4 bytes are now in original cameraColor format.
                else:
                    data.move(name, native.name + '/' + name)
            instruction = ('hdf5:/dagger/instructions_json' if meta.get('hdf5_only', False)
                           else episode/'instructions.json')
            write_teleop_fields(data, eef, joints, meta['task'], instruction)
            for alias, name in CAMERAS.items():
                dataset = data.create_dataset('cameraColor/' + name,
                    data=base64.b64encode(videos[alias]).decode('ascii'))
                dataset.attrs['mp4_sha256'] = hashlib.sha256(videos[alias]).hexdigest()
                if base64.b64decode(dataset[()], validate=True) != videos[alias]:
                    raise OSError('Embedded video differs from source')
            compressed_bytes(data['dagger'], 'frames_jsonl', frames)
            compressed_bytes(data['dagger'], 'events_jsonl', events)
            compressed_bytes(data['dagger'], 'metadata_json', json.dumps(meta, ensure_ascii=False).encode())
            instructions = (episode/'instructions.json').read_bytes() if (episode/'instructions.json').is_file() else json.dumps({'instruction':meta['task']}, ensure_ascii=False).encode()
            compressed_bytes(data['dagger'], 'instructions_json', instructions)
            review = episode/'correction_review.json'
            if review.is_file():
                compressed_bytes(data['dagger'], 'review_json', review.read_bytes())
            if (data['dagger/frames_jsonl'][:].tobytes() != frames
                    or data['dagger/events_jsonl'][:].tobytes() != events):
                raise OSError('Journal archive verification failed')
            write_labels(data, meta)
            data.attrs['schema'] = SCHEMA
            data.attrs['hdf5_only'] = bool(meta.get('hdf5_only', False))
            data.attrs['native_action_semantics'] = data.attrs['action_semantics']
            data.attrs['action_semantics'] = 'Native command increments under dagger/trace; construct training actions within continuous segments.'
            data.attrs['purpose'] = 'Full rollout in legacy teleop fields; native measured trace and intervention provenance under dagger/'
        # Reopen after close: fields/counts must survive before cleanup.
        with h5py.File(temporary, 'r') as data:
            if data['eef_pose'].shape != (len(rows), 14) or data['joint'].shape != (len(rows), 8):
                raise ValueError('Final teleop arrays do not match the rollout')
        temporary.replace(episode/'data.hdf5')
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    if not meta.get('hdf5_only', False):
        atomic_json(episode/'episode.json', meta)
        if not (episode/'instructions.json').exists():
            atomic_json(episode/'instructions.json', {'instruction': meta['task']})
    sidecars = ([episode/'episode.json', episode/'instructions.json', episode/'correction_review.json']
                if meta.get('hdf5_only', False) else [])
    for path in [episode/'frames.jsonl', episode/'events.jsonl', *external, *sidecars]:
        path.unlink(missing_ok=True)
    folder = episode/'videos'
    if folder.exists() and not any(folder.iterdir()):
        folder.rmdir()


def save_metadata(episode, meta):
    episode = Path(episode)
    with h5py.File(episode/'data.hdf5', 'a') as data:
        only_hdf5 = bool(data.attrs.get('hdf5_only', False))
        if data.attrs.get('schema') == SCHEMA:
            compressed_bytes(data['dagger'], 'metadata_json', json.dumps(meta, ensure_ascii=False).encode())
            write_labels(data, meta)
    if not only_hdf5:
        atomic_json(episode/'episode.json', meta)


def save_home_report(episode, audit):
    episode = Path(episode)
    meta = load_metadata(episode)
    if meta.get('storage_format') != SCHEMA:
        (episode/'return_home.json').write_text(json.dumps(audit, ensure_ascii=False, indent=2) + '\n')
        return
    meta['return_home'] = audit
    save_metadata(episode, meta)


def rebuild_index(directory):
    """Derived, rebuildable index, not a transactional collection stop counter."""
    directory = Path(directory)
    fields = ['episode', 'collection_stage', 'task', 'checkpoint', 'complete', 'frames', 'human_frames',
              'model_frames', 'outcome', 'outcome_confirmed', 'success_label', 'return_home', 'storage_format']
    with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8-sig', newline='',
                                     prefix='.manifest-', suffix='.tmp', dir=directory, delete=False) as stream:
        temporary = Path(stream.name)
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for episode in episode_paths(directory):
            path = episode/'episode.json'
            meta = load_metadata(episode)
            human = meta.get('correction_frames', 0)
            frames = meta.get('frames', 0)
            confirmed = meta.get('outcome_confirmed', False)
            valid = confirmed and meta.get('complete', False) and frames > 0 and meta.get('outcome') in ('success', 'failure', 'timeout')
            writer.writerow(dict(episode=path.parent.name, collection_stage=meta.get('collection_stage', 'unknown'),
                task=meta.get('task'), checkpoint=meta.get('checkpoint'), complete=meta.get('complete'),
                frames=frames, human_frames=human, model_frames=frames-human, outcome=meta.get('outcome'),
                outcome_confirmed=confirmed, success_label=int(meta['outcome']=='success') if valid else -1,
                return_home=meta.get('return_home', {}).get('status', ''), storage_format=meta.get('storage_format', 'legacy')))
    temporary.replace(directory/'manifest.csv')
