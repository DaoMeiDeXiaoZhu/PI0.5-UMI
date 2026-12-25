"""DAgger geometry, state transitions and recoverable local episode storage.

This module has no ROS or robot SDK side effects and is used by offline tests.
"""
import json
import math
import queue
import threading
import time
from pathlib import Path

import cv2
import h5py
import numpy as np
from scipy.spatial.transform import Rotation
from media import VideoFrames


CAMERAS = {
    "observation.images.pika_depth_l": "/gripper/camera/color/image_raw",
    "observation.images.pika_fish_l": "/gripper/camera_fisheye/color/image_raw",
}


def pose_matrix(pose):
    a = np.asarray(pose, dtype=float)
    if a.shape != (7,) or not np.isfinite(a).all() or np.linalg.norm(a[3:]) < 1e-6:
        raise ValueError("Invalid pose")
    T = np.eye(4)
    T[:3, :3] = Rotation.from_quat(a[3:]).as_matrix()
    T[:3, 3] = a[:3]
    return T


def pose_vector(T):
    quat = Rotation.from_matrix(T[:3, :3]).as_quat()
    if quat[3] < 0:
        quat = -quat
    return np.r_[T[:3, 3], quat]


def delta_action(reference, target, gripper):
    return np.r_[pose_vector(np.linalg.inv(reference) @ target), gripper]


def validate_action(action):
    a = np.asarray(action, dtype=float)
    if a.shape != (8,) or not np.isfinite(a).all() or np.linalg.norm(a[3:7]) < 1e-6:
        raise ValueError("Model action must be eight finite values with a nonzero quaternion")
    if not -0.1 <= a[7] <= 1.8:
        raise ValueError("Model gripper angle is outside its expected range")
    return a


def limit_target(current, target, cfg):
    """Bound motion before IK; reject targets outside the configured workspace."""
    if not np.isfinite(target).all():
        raise ValueError("Nonfinite target")
    if not cfg["min_z_m"] <= target[2, 3] <= cfg["max_z_m"]:
        raise ValueError(
            'Target height is outside the configured workspace: '
            f'measured_z={current[2, 3]:.6f}m, target_z={target[2, 3]:.6f}m, '
            f'allowed=[{cfg["min_z_m"]:.4f}, {cfg["max_z_m"]:.4f}]m')
    limited = current.copy()
    dp = target[:3, 3] - current[:3, 3]
    length = np.linalg.norm(dp)
    limited[:3, 3] += dp * min(1.0, cfg["max_translation_step_m"] / max(length, 1e-12))
    rot = Rotation.from_matrix(current[:3, :3].T @ target[:3, :3]).as_rotvec()
    angle = np.linalg.norm(rot)
    rot *= min(1.0, math.radians(cfg["max_rotation_step_deg"]) / max(angle, 1e-12))
    limited[:3, :3] = current[:3, :3] @ Rotation.from_rotvec(rot).as_matrix()
    return limited


class ModelHeightGuard:
    """Validate measured workspace and apply the configured target clipping policy."""
    def __init__(self, cfg):
        self.lower, self.upper = cfg['min_z_m'], cfg['max_z_m']
        settings = cfg.get('model_height_guard', {})
        self.max_clip = settings.get('max_clip_m', 0.)
        self.max_seconds = settings.get('max_continuous_seconds', .5)
        self.measured_tolerance = settings.get('measured_tolerance_m', 0.)
        self.target_policy = settings.get('target_policy', 'bounded')
        if (not np.isfinite([self.lower, self.upper, self.max_clip, self.max_seconds]).all()
                or self.lower >= self.upper or not 0 <= self.max_clip <= .005
                or not 0 < self.max_seconds <= .5):
            raise ValueError('Invalid model height guard settings')
        if not np.isfinite(self.measured_tolerance) or not 0 <= self.measured_tolerance <= .001:
            raise ValueError('Invalid measured height tolerance')
        if self.target_policy not in ('bounded', 'clip'):
            raise ValueError('Invalid model height target policy')
        self.reset()

    def reset(self):
        self.since = None
        self.boundary = None

    def apply(self, current, target, now):
        if not np.isfinite(target).all() or not np.isfinite(current).all():
            raise ValueError('Nonfinite workspace pose')
        if not self.lower - self.measured_tolerance <= current[2, 3] <= self.upper + self.measured_tolerance:
            raise RuntimeError(f'Measured height outside workspace: z={current[2, 3]:.4f}m; paused')
        height = target[2, 3]
        clipped = float(np.clip(height, self.lower, self.upper))
        overshoot = abs(height - clipped)
        if self.target_policy == 'clip':
            # Original inference clamps the cumulative target, not the arm's
            # physical limits. Never send the out-of-workspace prediction.
            result = target.copy()
            result[2, 3] = clipped
            return result, bool(overshoot)
        if not overshoot:
            self.reset()
            return target.copy(), False
        detail = (f'measured_z={current[2, 3]:.4f}m, target_z={height:.4f}m, '
                  f'allowed=[{self.lower:.4f}, {self.upper:.4f}]m')
        if overshoot > self.max_clip + 1e-12:
            raise RuntimeError('Height overshoot exceeds clip allowance: ' + detail)
        if self.since is None or clipped != self.boundary:
            self.since, self.boundary = now, clipped
        if now - self.since >= self.max_seconds:
            raise RuntimeError('Model continuously requests height outside workspace: ' + detail)
        result = target.copy()
        result[2, 3] = clipped
        return result, True


def start_pose_error(current, reference):
    distance = float(np.linalg.norm(current[:3, 3] - reference[:3, 3]))
    angle = float(np.degrees(Rotation.from_matrix(reference[:3, :3].T @ current[:3, :3]).magnitude()))
    return distance, angle


class Mode:
    """Generation invalidates every model response crossing a control handover."""
    def __init__(self):
        self.phase = "paused"
        self.generation = 0
        self.actions = []
        self.raw_actions = []
        self.committed = 0

    def change(self, phase):
        if phase not in ("paused", "model", "human"):
            raise ValueError(phase)
        self.phase = phase
        self.generation += 1
        self.actions.clear()
        self.raw_actions.clear()
        self.committed = 0

    def accept(self, generation, actions, raw_actions=None, action_index_before=None):
        if self.phase != "model" or generation != self.generation:
            return False
        array = np.asarray(actions, dtype=float)
        if array.ndim != 2 or array.shape[1] != 8 or not 1 <= len(array) <= 100:
            raise ValueError("Invalid model chunk shape")
        validated = [validate_action(a).copy() for a in array]
        original = []
        skip = 0
        if raw_actions is not None:
            raw = np.asarray(raw_actions, dtype=float)
            if raw.shape != array.shape or not np.isfinite(raw).all():
                raise ValueError('Invalid RTC raw action chunk')
            if (not isinstance(action_index_before, int) or isinstance(action_index_before, bool)
                    or not 0 <= action_index_before <= self.committed):
                raise ValueError('Invalid RTC action consumption index')
            # Count only commands actually dispatched, including slow/empty queues.
            # Cold-start predictions have zero executed steps and lose no prefix.
            skip = self.committed - action_index_before
            if skip >= len(validated):
                raise ValueError('RTC prediction is already exhausted; paused instead of replaying old actions')
            original = [a.copy() for a in raw[skip:]]
        self.actions = validated[skip:]
        self.raw_actions = original
        return True

    def consume(self):
        """Advance RTC progress only after a robot command was dispatched."""
        if not self.actions:
            raise RuntimeError('No model action to commit')
        self.actions.pop(0)
        if self.raw_actions:
            self.raw_actions.pop(0)
        self.committed += 1


class GripperSlew:
    def __init__(self, initial, speed, deadband):
        self.value = float(np.clip(initial, 0, 1.67))
        self.speed = speed
        self.deadband = deadband

    def step(self, desired, dt):
        if not math.isfinite(desired):
            raise ValueError("Invalid gripper command")
        desired = float(np.clip(desired, 0, 1.67))
        delta = desired - self.value
        if abs(delta) >= self.deadband:
            self.value += float(np.clip(delta, -self.speed * dt, self.speed * dt))
        return self.value


class EpisodeWriter:
    """Write camera streams + journal, then an indexed HDF5 on finish.

    A bounded writer queue never silently drops correction frames. An unfinished
    episode keeps frames.jsonl; MP4 streams need a normal close to finalize.
    """
    def __init__(self, session, metadata):
        session = Path(session)
        session.mkdir(parents=True, exist_ok=True)
        i = 0
        while True:
            self.path = session / f"episode{i:04d}"
            try:
                self.path.mkdir()
                break
            except FileExistsError:
                i += 1
        self.metadata = {**metadata, "complete": False, "started_unix": time.time()}
        self._metadata()
        (self.path / 'instructions.json').write_text(
            json.dumps({'instruction': metadata['task']}, ensure_ascii=False) + '\n', encoding='utf-8')
        self.events = (self.path / "events.jsonl").open("w", encoding="utf-8")
        self.frames = (self.path / "frames.jsonl").open("w", encoding="utf-8")
        self.pending = queue.Queue(maxsize=90)
        self.error = None
        self.count = 0
        self.video = (VideoFrames(self.path, metadata['fps'])
                      if metadata.get('image_storage') == 'video' else None)
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _metadata(self):
        tmp = self.path / "episode.json.tmp"
        tmp.write_text(json.dumps(self.metadata, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.path / "episode.json")

    def event(self, kind, **details):
        self.events.write(json.dumps({"time_unix": time.time(), "event": kind, **details}, ensure_ascii=False) + "\n")
        self.events.flush()

    def append(self, row, images):
        if self.error:
            raise RuntimeError(f"Episode storage failed: {self.error}")
        self.pending.put_nowait((row, images))

    def _run(self):
        while True:
            item = self.pending.get()
            try:
                if item is None:
                    if self.video:
                        self.video.close()
                        if not self.error:
                            self.video.validate(self.count)
                    return
                if self.error:
                    continue
                row, images = item
                row = {**row, "index": self.count, "images": {}}
                for key, image in images.items():
                    if self.video:
                        row['images'][key] = self.video.write(key, image, self.count)
                        continue
                    relative = Path("images") / key.rsplit(".", 1)[-1] / f"{self.count:06d}.jpg"
                    path = self.path / relative
                    path.parent.mkdir(parents=True, exist_ok=True)
                    # Input snapshots are RGB; JPEG encoder expects BGR.
                    if not cv2.imwrite(str(path), image[:, :, ::-1]):
                        raise OSError(f"Could not write {path}")
                    row["images"][key] = str(relative)
                self.frames.write(json.dumps(row, ensure_ascii=False) + "\n")
                self.frames.flush()
                self.count += 1
            except Exception as exc:
                self.error = exc
                if item is None:
                    return
            finally:
                self.pending.task_done()

    def close(self, reason="operator"):
        self.pending.put(None)
        self.thread.join()
        self.frames.close()
        self.events.close()
        if self.error:
            self.metadata.update(storage_error=str(self.error), frames=self.count, stop_reason=reason)
            self._metadata()
            raise RuntimeError(f"Storage failed; preserved raw data at {self.path}: {self.error}")
        rows = [json.loads(s) for s in (self.path / "frames.jsonl").read_text().splitlines()]
        # This is a DAgger-specific schema, not the legacy UMI base64-video schema.
        temporary = self.path / "data.hdf5.tmp"
        with h5py.File(temporary, "w") as f:
            f.attrs["schema"] = "umi_dagger_v1"
            f.attrs['purpose'] = 'auxiliary DAgger trace; teleop/ contains legacy teleop training HDF5'
            f.attrs["task"] = self.metadata["task"]
            f.attrs["action_semantics"] = "body-frame increment of commanded target; gripper angle in radians"
            widths = {"observation_state": 8, "eef_pose": 8, "joint_degrees": 7,
                      "command_joint_degrees": 7, "action": 8,
                      "command_reference_pose": 7, "command_target_pose": 7}
            for key in ("timestamp", "observation_state", "eef_pose", "joint_degrees", "command_joint_degrees", "action", "command_reference_pose", "command_target_pose", "intervention", "generation", "hand_angle", "hand_error", "control_dt"):
                dtype = bool if key == "intervention" else (int if key == "generation" else float)
                data = np.asarray([r[key] for r in rows], dtype=dtype)
                if key in widths:
                    data = data.reshape(-1, widths[key])
                f.create_dataset(key, data=data)
            for key in CAMERAS:
                f.create_dataset(f"images/{key}", data=np.array([r["images"][key] for r in rows], dtype=h5py.string_dtype()))
        temporary.replace(self.path / "data.hdf5")
        self.metadata.update(complete=True, frames=len(rows), correction_frames=sum(r["intervention"] for r in rows), stop_reason=reason, finished_unix=time.time())
        self._metadata()
        return self.path
