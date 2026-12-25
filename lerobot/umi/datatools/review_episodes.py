#!/usr/bin/env python3
"""
Episode review tool for 3Dmouse_data.

Controls:
  Q       - mark as problem, move to problem/ folder, go to next
  SPACE   - pause / resume
  N/Enter - skip to next episode (keep)
  P       - go back to previous episode
  R       - restart current episode
  +/=     - speed up (0.5x → 1x → 2x → 4x → 8x)
  -       - slow down
  ESC     - quit

Usage:
  python3 review_episodes.py [data_dir]
  default data_dir: /home/sjn/3Dmouse_data
"""

import os
import sys
import shutil
import base64
import tempfile
import h5py
import cv2
import numpy as np
from pathlib import Path


def ep_num(p):
    try:
        return int(p.name.replace('episode', ''))
    except ValueError:
        return 0


def find_episodes(data_dir: Path):
    """Return all episode dirs sorted by date folder then episode number.

    Supports both:
      data_dir/date_dir/episodeN/data.hdf5   (multi-day root)
      data_dir/episodeN/data.hdf5            (single-day folder passed directly)
    """
    episodes = []
    skip_dirs = {'scripts', 'problem'}

    # Single-day folder: episodeN dirs directly under data_dir.
    if any((p / 'data.hdf5').exists() for p in data_dir.iterdir() if p.is_dir()):
        for ep_dir in sorted(data_dir.iterdir(), key=ep_num):
            if ep_dir.is_dir() and (ep_dir / 'data.hdf5').exists():
                episodes.append(ep_dir)
        return episodes

    for date_dir in sorted(data_dir.iterdir()):
        if not date_dir.is_dir() or date_dir.name in skip_dirs:
            continue
        for ep_dir in sorted(date_dir.iterdir(), key=ep_num):
            if (ep_dir / 'data.hdf5').exists():
                episodes.append(ep_dir)
    return episodes


def extract_videos(hdf5_path: Path, tmp_dir: str):
    """Decode both cameras from HDF5 into temp mp4 files. Returns (path1, path2)."""
    with h5py.File(hdf5_path, 'r') as f:
        cam = f['cameraColor']
        fisheye_key = 'pikaGripperFisheyeCamera' if 'pikaGripperFisheyeCamera' in cam else 'pikaFisheyeCamera'
        depth_key   = 'pikaGripperDepthCamera'   if 'pikaGripperDepthCamera'   in cam else 'pikaDepthCamera'
        fisheye_bytes = base64.b64decode(cam[fisheye_key][()])
        depth_bytes   = base64.b64decode(cam[depth_key][()])

    p1 = os.path.join(tmp_dir, 'fisheye.mp4')
    p2 = os.path.join(tmp_dir, 'depth.mp4')
    with open(p1, 'wb') as f: f.write(fisheye_bytes)
    with open(p2, 'wb') as f: f.write(depth_bytes)
    return p1, p2


def move_to_problem(ep_path: Path, data_dir: Path):
    rel = ep_path.relative_to(data_dir)
    dest = data_dir / 'problem' / rel
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(ep_path), str(dest))
    print(f"  -> moved to problem/{rel}")


def put_text(img, text, pos, scale=0.55, color=(0, 255, 0), thickness=1):
    cv2.putText(img, text, pos, cv2.FONT_HERSHEY_SIMPLEX, scale, (0,0,0), thickness+2)
    cv2.putText(img, text, pos, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness)


def play_episode(ep_path: Path, data_dir: Path, idx: int, total: int) -> str:
    """Play episode. Returns 'next', 'prev', 'problem', or 'quit'."""
    hdf5 = ep_path / 'data.hdf5'
    label = f"{ep_path.parent.name}/{ep_path.name}"
    print(f"[{idx+1}/{total}] {label}  (extracting videos...)", end='\r')

    with tempfile.TemporaryDirectory() as tmp_dir:
        try:
            p1, p2 = extract_videos(hdf5, tmp_dir)
        except Exception as e:
            print(f"\n  Error: {e} — skipping")
            return 'next'

        cap1 = cv2.VideoCapture(p1)
        cap2 = cv2.VideoCapture(p2)
        fps = cap1.get(cv2.CAP_PROP_FPS) or 30.0
        n_frames = int(cap1.get(cv2.CAP_PROP_FRAME_COUNT))
        delay_ms = max(1, int(1000 / fps))

        SPEEDS = [0.5, 1.0, 2.0, 4.0, 8.0]
        speed_idx = 1  # start at 1x
        paused = False
        result = 'next'
        frame_idx = 0
        last_combined = None

        print(f"[{idx+1}/{total}] {label}  ({n_frames} frames @ {fps:.0f}fps)")

        while True:
            speed = SPEEDS[speed_idx]
            # At speed > 1x, skip extra frames to keep real-time pacing
            skip = max(0, int(speed) - 1)
            # delay: shrink for fast, grow for slow
            cur_delay = max(1, int(delay_ms / speed))

            if not paused:
                ret1, f1 = cap1.read()
                ret2, f2 = cap2.read()

                if not ret1 or not ret2:
                    break

                frame_idx += 1

                # Skip frames for higher speeds
                for _ in range(skip):
                    ok1 = cap1.grab()
                    ok2 = cap2.grab()
                    if ok1 and ok2:
                        frame_idx += 1
                    else:
                        break

                # Match heights
                h1, w1 = f1.shape[:2]
                h2, w2 = f2.shape[:2]
                if h1 != h2:
                    f2 = cv2.resize(f2, (int(w2 * h1 / h2), h1))

                combined = np.hstack([f1, f2])
                H, W = combined.shape[:2]

                # Speed label
                speed_str = f"{speed:.1f}x" if speed != int(speed) else f"{int(speed)}x"

                # Overlay
                put_text(combined, f"[{idx+1}/{total}] {label}", (8, 28), color=(0,255,0))
                put_text(combined, f"frame {frame_idx}/{n_frames}  {speed_str}", (8, 52), color=(200,200,200))
                put_text(combined, "Q=problem  SPC=pause  N/Enter=next  P=prev  R=restart  +/-=speed  ESC=quit",
                         (8, H - 22), scale=0.45, color=(200,200,200))

                # Progress bar
                bar_x, bar_y, bar_h = 8, H - 12, 6
                bar_w = W - 16
                cv2.rectangle(combined, (bar_x, bar_y), (bar_x+bar_w, bar_y+bar_h), (60,60,60), -1)
                prog = int(bar_w * frame_idx / n_frames) if n_frames > 0 else 0
                cv2.rectangle(combined, (bar_x, bar_y), (bar_x+prog, bar_y+bar_h), (0,200,80), -1)

                last_combined = combined
                cv2.imshow('Episode Review', combined)

            key = cv2.waitKey(30 if paused else cur_delay) & 0xFF

            if key == ord('q') or key == ord('Q'):
                result = 'problem'
                break
            elif key == ord(' '):
                paused = not paused
                if paused and last_combined is not None:
                    tmp = last_combined.copy()
                    H, W = tmp.shape[:2]
                    put_text(tmp, "PAUSED", (W//2 - 40, H//2), scale=1.2, color=(0,200,255), thickness=2)
                    cv2.imshow('Episode Review', tmp)
            elif key in (ord('n'), ord('N'), 13):  # 13 = Enter
                result = 'next'
                break
            elif key in (ord('p'), ord('P')):  # previous episode
                result = 'prev'
                break
            elif key in (ord('r'), ord('R')):
                cap1.set(cv2.CAP_PROP_POS_FRAMES, 0)
                cap2.set(cv2.CAP_PROP_POS_FRAMES, 0)
                frame_idx = 0
                paused = False
            elif key in (ord('+'), ord('=')):
                speed_idx = min(speed_idx + 1, len(SPEEDS) - 1)
            elif key == ord('-'):
                speed_idx = max(speed_idx - 1, 0)
            elif key == 27:  # ESC
                result = 'quit'
                break

        cap1.release()
        cap2.release()

    return result


def main():
    data_dir = Path(sys.argv[1] if len(sys.argv) > 1 else '/home/user/pika_data/0708_3Dmouse_pickup').resolve()

    if not data_dir.is_dir():
        print(f"Error: {data_dir} not found")
        sys.exit(1)

    print(f"Scanning: {data_dir}")
    episodes = find_episodes(data_dir)
    if not episodes:
        print("No episodes found.")
        sys.exit(0)

    print(f"Found {len(episodes)} episodes")
    print("Q=problem | SPACE=pause | N/Enter=next | P=prev | R=restart | +/-=speed | ESC=quit\n")

    cv2.namedWindow('Episode Review', cv2.WINDOW_NORMAL)
    cv2.resizeWindow('Episode Review', 1280, 520)

    i = 0
    moved = 0
    reviewed = 0
    while i < len(episodes):
        ep = episodes[i]
        if not ep.exists():
            # Already moved in a previous run
            i += 1
            continue

        action = play_episode(ep, data_dir, i, len(episodes))
        reviewed = max(reviewed, i + 1)

        if action == 'problem':
            move_to_problem(ep, data_dir)
            moved += 1
            i += 1
        elif action == 'next':
            i += 1
        elif action == 'prev':
            # Find the nearest previous episode that still exists
            j = i - 1
            while j >= 0 and not episodes[j].exists():
                j -= 1
            if j >= 0:
                i = j
            # If none exists before this one, replay the current episode
        elif action == 'quit':
            break

    cv2.destroyAllWindows()
    print(f"\nDone. Reviewed {reviewed}/{len(episodes)} episodes, moved {moved} to problem/")


if __name__ == '__main__':
    main()
