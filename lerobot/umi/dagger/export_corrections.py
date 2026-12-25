#!/usr/bin/env python3
"""Export reviewed, continuous human corrections to a new local LeRobot dataset."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from teleop_format import training_frames
from media import FrameReader
from review_corrections import reviewed_rows
from episode_io import load_rows, load_metadata, episode_paths

CAMERA_KEYS = ('observation.images.pika_depth_l', 'observation.images.pika_fish_l')


def correction_segments(rows, max_gap):
    """Never create an action chunk across a handover, model frame or time gap."""
    segment = []
    for row in rows:
        human = row.get('intervention') is True
        continuous = (segment and row['generation'] == segment[-1]['generation']
                      and ('index' not in row or row['index'] == segment[-1]['index'] + 1)
                      and 0 < row['timestamp'] - segment[-1]['timestamp'] <= max_gap)
        if segment and (not human or not continuous):
            yield segment
            segment = []
        if human:
            segment.append(row)
    if segment:
        yield segment


def segment_timing(rows, fps, max_deviation=.2):
    """Reject a different real cadence instead of relabelling it as nominal fps."""
    if not np.isfinite(fps) or fps <= 0 or int(fps) != fps:
        raise ValueError('记录中的 fps 必须是正整数；不能通过改元数据转换采样率')
    stamps = np.asarray([row['timestamp'] for row in rows], dtype=float)
    if not np.isfinite(stamps).all():
        raise ValueError('Invalid frame timestamp')
    if len(stamps) < 2:
        return {'configured_fps': fps, 'measured_fps': None, 'median_interval_seconds': None}
    intervals = np.diff(stamps)
    if np.any(intervals <= 0):
        raise ValueError('Frame timestamps must increase')
    expected = 1. / fps
    mean, median = float(intervals.mean()), float(np.median(intervals))
    if any(abs(value / expected - 1.) > max_deviation + 1e-6 for value in (mean, median)):
        raise ValueError(f'实际采样节奏与 {fps} Hz 不符：平均 {1/mean:.2f} Hz，'
                         f'中位间隔 {median:.4f}s。请检查采集耗时；不要只修改 fps。')
    if np.any(np.abs(intervals / expected - 1.) > max_deviation + 1e-6):
        raise ValueError('帧间隔抖动超过允许偏差，不能作为固定时间尺度动作标签')
    return {'configured_fps': fps, 'measured_fps': 1/mean,
            'median_interval_seconds': median, 'max_interval_seconds': float(intervals.max())}


def timed_segments(rows, fps, max_gap, deviation):
    """Split around jitter or missing labels; never interpolate across a handover."""
    for segment in correction_segments(rows, max_gap):
        part = []
        for row in segment:
            if part and abs((row['timestamp'] - part[-1]['timestamp']) * fps - 1) > deviation + 1e-6:
                yield part
                part = []
            part.append(row)
        if part:
            yield part


def label_quality(row, metadata):
    sync = metadata.get('config', {}).get('sensor_sync', {})
    if not sync.get('enabled'):
        return True  # Legacy files retain their unverified synchronization provenance.
    stamps = row.get('sensor_timestamps', {})
    required = [*CAMERA_KEYS, 'pose', 'hand', 'gripper']
    if any(k not in stamps or not np.isfinite(stamps[k]) for k in required):
        return False
    values = [stamps[k] for k in required]
    return (max(values) - min(values) <= sync['max_skew_seconds'] + 1e-6
            and abs(stamps[CAMERA_KEYS[0]] - stamps[CAMERA_KEYS[1]]) <= sync['camera_skew_seconds'] + 1e-6
            and all(-.001 <= row['timestamp'] - stamp <= sync['max_age_seconds'] for stamp in values))


def select_segments(source, min_frames, max_gap, max_timing_deviation=.2):
    if min_frames < 2 or not np.isfinite(max_gap) or max_gap <= 0 or not 0 < max_timing_deviation < 1:
        raise ValueError('Need at least two physical frames, positive max_gap and valid timing tolerance')
    selected, skipped = [], []
    dagger_episodes = 0
    for episode in episode_paths(source):
        meta = episode/'episode.json'
        data = load_metadata(episode)
        if data.get('schema') != 'umi_dagger_v1':
            continue
        dagger_episodes += 1
        if not data.get('complete'):
            skipped.append({'episode': str(meta.parent), 'reason': 'incomplete episode'})
            continue
        rows = load_rows(meta.parent)
        indices = [row['index'] for row in rows]
        if any(type(index) is not int or index < 0 for index in indices) or indices != sorted(set(indices)):
            raise ValueError('Source frame indices must be unique, ordered nonnegative integers')
        segment_timing([], data['fps'], max_timing_deviation)
        rows, reason = reviewed_rows(meta.parent, rows)
        if reason:
            skipped.append({'episode': str(meta.parent), 'reason': reason})
            continue
        if not isinstance(data.get('task'), str) or not data['task'].strip():
            raise ValueError(f'Missing task in {meta.parent}')
        if any(not np.isfinite(row['timestamp']) for row in rows):
            raise ValueError(f'Invalid timestamp in {meta.parent}')
        valid_rows = [row for row in rows if label_quality(row, data)]
        if len(valid_rows) != len(rows):
            skipped.append({'episode': str(meta.parent), 'reason': 'sensor/action timestamp mismatch',
                            'frames': len(rows) - len(valid_rows)})
        rows = valid_rows
        for segment in timed_segments(rows, data['fps'], max_gap, max_timing_deviation):
            if len(segment) < min_frames:
                skipped.append({'episode': str(meta.parent), 'reason': 'short correction', 'frames': len(segment)})
                continue
            with FrameReader(meta.parent) as reader:
                for row in segment:
                    for key in ('observation_state', 'action'):
                        value = np.asarray(row[key], dtype=np.float32)
                        if value.shape != (8,) or not np.isfinite(value).all():
                            raise ValueError(f'Invalid {key} in {meta.parent}')
                    if np.linalg.norm(row['action'][3:7]) < 1e-6:
                        raise ValueError(f'Invalid action quaternion in {meta.parent}')
                    if np.linalg.norm(row['observation_state'][3:7]) < 1e-6:
                        raise ValueError(f'Invalid state quaternion in {meta.parent}')
                    for key in CAMERA_KEYS:
                        reader.read(row['images'][key])
            segment_timing(segment, data['fps'], max_timing_deviation)
            selected.append((meta.parent, data, segment))
    if not dagger_episodes and next(source.rglob('data.hdf5'), None) is not None:
        raise ValueError('发现 HDF5，但没有 umi_dagger_v1 条目元信息。'
                         '旧普通采集格式不能使用这个 DAgger 导出器。')
    return selected, skipped


def export(source, destination, repo_id, min_frames=2, max_gap=.1, plan=False,
           report_path=None, max_timing_deviation=.2):
    selected, skipped = select_segments(source, min_frames, max_gap, max_timing_deviation)
    fps_values = {meta['fps'] for _, meta, _ in selected}
    if len(fps_values) > 1:
        raise ValueError('混合帧率不可直接导出；先统一时间尺度和动作定义')
    print(f'可导出人工纠正片段：{len(selected)}；帧数：{sum(len(s[2]) for s in selected)}')
    segments_report = []
    for path, meta, rows in selected:
        timing = segment_timing(rows, meta['fps'], max_timing_deviation)
        print(f'{path}: {len(rows)} 帧，标称 {meta["fps"]} Hz，任务 {meta["task"]}')
        segments_report.append({'source_episode': str(path.resolve()), 'frames': len(rows),
                                'generation': rows[0]['generation'], 'timing': timing})
    for item in skipped:
        print(f'跳过 {item["episode"]}：{item["reason"]}')
    if report_path is not None:
        report_path = Path(report_path)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        with report_path.open('x', encoding='utf-8') as output:
            json.dump({'source': str(source.resolve()), 'selected_segments': segments_report,
                       'skipped': skipped, 'min_frames': min_frames, 'max_gap_seconds': max_gap,
                       'max_timing_deviation': max_timing_deviation,
                       'note': '软件预检查；不等于人工画面审核、精确传感器同步或训练语义已验证'},
                      output, ensure_ascii=False, indent=2)
        print(f'预检查报告：{report_path}')
    if plan:
        return selected, skipped
    if not selected:
        raise ValueError('没有已审核接受的人工纠正片段；未创建数据集。')
    if destination.exists():
        raise FileExistsError(f'目标已存在，不覆盖：{destination}')
    from lerobot.configs import VideoEncoderConfig
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    features = {k: {'dtype': 'video', 'shape': (3, 224, 224),
                    'names': ['channels', 'height', 'width']} for k in CAMERA_KEYS}
    features.update({k: {'dtype': 'float32', 'shape': (8,)}
                     for k in ('observation.state', 'action')})
    dataset = LeRobotDataset.create(
        repo_id=repo_id, root=destination, fps=int(next(iter(fps_values))),
        features=features, robot_type=None, use_videos=True,
        camera_encoder=VideoEncoderConfig(vcodec='h264', crf=18, preset='fast'),
        image_writer_threads=2,
    )
    manifest = {'schema': 'umi_dagger_corrections_v2', 'source': str(source.resolve()),
                'training_contract': 'original_teleop_next_frame_v1',
                'human_only': True, 'review': 'explicit frame-range review, independent of task outcome',
                'action_semantics': 'original teleop: current-to-next sent-FK body delta, next hardware encoder angle',
                'max_gap_seconds': max_gap, 'max_timing_deviation': max_timing_deviation,
                'episodes': [], 'skipped': skipped, 'complete': False}
    manifest_path = destination/'correction_provenance.json'
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+'\n')
    try:
        for path, meta, rows in selected:
            with FrameReader(path) as reader:
                for row, state, action in training_frames(rows, meta.get('robot_anchor_pose')):
                    frame = {'task': meta['task'],
                             'observation.state': state,
                             'action': action}
                    for key in CAMERA_KEYS:
                        image = reader.read(row['images'][key])
                        rgb = cv2.cvtColor(cv2.resize(image, (224,224), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
                        frame[key] = rgb.transpose(2,0,1).astype(np.float32)/255.
                    dataset.add_frame(frame)
            dataset.save_episode(parallel_encoding=False)
            manifest['episodes'].append({'source_episode': str(path.resolve()),
                                         'generation': rows[0]['generation'], 'frames': len(rows) - 1,
                                         'source_frame_indices': [r['index'] for r in rows[:-1]],
                                         'future_frame_indices': [r['index'] for r in rows[1:]],
                                         'source_timestamps': [r['timestamp'] for r in rows[:-1]],
                                         'timing': segment_timing(rows, meta['fps'], max_timing_deviation),
                                         'task': meta['task'], 'checkpoint': meta.get('checkpoint'),
                                         'robot_anchor_pose': meta.get('robot_anchor_pose')})
    finally:
        dataset.finalize()
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+'\n')
    manifest['complete'] = True
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+'\n')
    print(f'已导出：{destination}。未上传、未启动训练。')
    return selected, skipped


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=Path('/home/user/pika_data/dagger'))
    parser.add_argument('--output', type=Path, default=Path('/home/user/umidata/dagger_snacks_corrections'))
    parser.add_argument('--repo-id', default='local/dagger_snacks_corrections')
    parser.add_argument('--min-frames', type=int, default=2)
    parser.add_argument('--max-gap', type=float, default=.1)
    parser.add_argument('--plan', action='store_true')
    parser.add_argument('--report', type=Path, help='预检查报告，新文件，拒绝覆盖')
    parser.add_argument('--max-timing-deviation', type=float, default=.2,
                        help='平均/中位帧间隔相对标称间隔的允许偏差，默认 0.2')
    args = parser.parse_args()
    if (not args.source.is_dir() or args.min_frames < 1 or not np.isfinite(args.max_gap)
            or args.max_gap <= 0 or not 0 < args.max_timing_deviation < 1):
        parser.error('source 必须存在；min-frames/max-gap 为正数；时序允许偏差在 0 和 1 之间')
    export(args.source, args.output, args.repo_id, args.min_frames, args.max_gap, args.plan,
           args.report, args.max_timing_deviation)


if __name__ == '__main__':
    main()
