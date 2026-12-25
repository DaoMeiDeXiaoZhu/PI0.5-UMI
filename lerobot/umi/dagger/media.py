"""Native camera storage and frame-addressed reading, independent of ROS/SDK."""
from pathlib import Path
import base64
import tempfile

import cv2
import h5py


class FrameReader:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.captures = {}
        self.temporary = None
        self.extracted = {}

    def __enter__(self):
        return self

    def __exit__(self, *args):
        for capture, _ in self.captures.values():
            capture.release()
        if self.temporary is not None:
            self.temporary.cleanup()

    def read(self, reference):
        name, separator, index = reference.partition('#frame=')
        path = (self.root / name).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError(f'Invalid image path: {reference}')
        if not path.is_file() and separator:
            relative = path.relative_to(self.root)
            if relative.parent != Path('videos') or relative.suffix != '.mp4':
                raise ValueError(f'Invalid video path: {reference}')
            if relative not in self.extracted:
                if self.temporary is None:
                    self.temporary = tempfile.TemporaryDirectory(prefix='dagger-video-')
                with h5py.File(self.root / 'data.hdf5') as data:
                    if 'embedded_videos/' + relative.stem in data:
                        payload = data['embedded_videos/' + relative.stem][:].tobytes()
                    else:
                        names = {'pika_depth_l': 'pikaGripperDepthCamera',
                                 'pika_fish_l': 'pikaGripperFisheyeCamera'}
                        payload = base64.b64decode(data['cameraColor/' + names[relative.stem]][()], validate=True)
                extracted = Path(self.temporary.name) / relative.name
                extracted.write_bytes(payload)
                self.extracted[relative] = extracted
            path = self.extracted[relative]
        if not path.is_file():
            raise ValueError(f'Invalid image path: {reference}')
        if not separator:
            frame = cv2.imread(str(path))
        else:
            if not index.isdecimal():
                raise ValueError(f'Invalid video frame: {reference}')
            index = int(index)
            if path not in self.captures:
                self.captures[path] = (cv2.VideoCapture(str(path)), 0)
            capture, next_index = self.captures[path]
            if next_index != index:
                if not capture.set(cv2.CAP_PROP_POS_FRAMES, index):
                    raise ValueError(f'Cannot seek: {reference}')
            ok, frame = capture.read()
            self.captures[path] = (capture, index + 1)
            if not ok:
                frame = None
        if frame is None:
            raise ValueError(f'Cannot decode image: {reference}')
        return frame


class VideoFrames:
    def __init__(self, root, fps):
        self.root, self.fps = Path(root), fps
        self.streams = {}

    def write(self, key, rgb, index):
        relative = Path('videos') / (key.rsplit('.', 1)[-1] + '.mp4')
        height, width = rgb.shape[:2]
        if key not in self.streams:
            (self.root / relative).parent.mkdir(exist_ok=True)
            writer = cv2.VideoWriter(str(self.root / relative),
                                     cv2.VideoWriter_fourcc(*'mp4v'), self.fps, (width, height))
            if not writer.isOpened():
                writer.release()
                raise OSError(f'Cannot create video: {relative}')
            self.streams[key] = (writer, (height, width), relative)
        writer, shape, _ = self.streams[key]
        if (height, width) != shape or height % 2 or width % 2:
            raise ValueError('Video camera dimensions must remain constant and be even')
        writer.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        return f'{relative}#frame={index}'

    def close(self):
        for writer, _, _ in self.streams.values():
            writer.release()

    def validate(self, expected):
        for _, _, relative in self.streams.values():
            capture = cv2.VideoCapture(str(self.root / relative))
            try:
                count = 0
                while capture.read()[0]:
                    count += 1
                if count != expected:
                    raise OSError(f'Video frame count mismatch: {relative}: {count} != {expected}')
            finally:
                capture.release()
