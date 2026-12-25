"""Embed validated native MP4 bytes in HDF5, then remove external copies."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

import cv2
import h5py
import numpy as np
from episode_io import load_metadata
from episode_storage import save_metadata


def pack(episode):
    episode = Path(episode)
    meta = load_metadata(episode)
    if not meta.get('complete'):
        raise ValueError('Cannot pack an incomplete episode')
    paths = sorted((episode / 'videos').glob('*.mp4'))
    if not paths:
        return
    temporary = episode / 'data.hdf5.pack.tmp'
    if temporary.exists():
        raise FileExistsError(temporary)
    shutil.copy2(episode / 'data.hdf5', temporary)
    try:
        with h5py.File(temporary, 'a') as data:
            for path in paths:
                capture = cv2.VideoCapture(str(path))
                try:
                    count = 0
                    while capture.read()[0]:
                        count += 1
                finally:
                    capture.release()
                if count != meta['frames']:
                    raise ValueError(f'Incomplete video: {path}: {count} != {meta["frames"]}')
                payload = path.read_bytes()
                key = 'embedded_videos/' + path.stem
                if key in data:
                    if data[key][:].tobytes() != payload:
                        raise ValueError(f'Conflicting embedded video: {path}')
                else:
                    dataset = data.create_dataset(key, data=np.frombuffer(payload, dtype=np.uint8))
                    dataset.attrs['format'] = 'mp4'
                    dataset.attrs['sha256'] = hashlib.sha256(payload).hexdigest()
                if data[key][:].tobytes() != payload:
                    raise OSError(f'Embedded video verification failed: {path}')
            data.attrs['camera_storage'] = 'embedded MP4 bytes; external frame references resolve via embedded_videos'
        temporary.replace(episode / 'data.hdf5')
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    # Only delete the byte-identical files AFTER atomic HDF5 publication.
    for path in paths:
        path.unlink()
    if not any((episode / 'videos').iterdir()):
        (episode / 'videos').rmdir()
    meta['video_storage'] = 'embedded_videos in data.hdf5; external MP4 copies removed'
    save_metadata(episode, meta)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('episode', type=Path)
    pack(parser.parse_args().episode)
