"""Save continuous human corrections in the original teleop HDF5 format."""
import argparse
import base64
import json
from pathlib import Path
import shutil
import tempfile

import cv2
import h5py

from export_corrections import select_segments, segment_timing
from teleop_format import teleop_arrays, write_teleop_fields
from media import FrameReader

CAMERAS = {'observation.images.pika_depth_l': 'pikaGripperDepthCamera',
           'observation.images.pika_fish_l': 'pikaGripperFisheyeCamera'}


def encoded_video(source, rows, key, fps, folder):
    path = folder / (key.rsplit('.', 1)[-1] + '.mp4')
    with FrameReader(source) as reader:
        first = reader.read(rows[0]['images'][key])
    height, width = first.shape[:2]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError('无法创建mp4v视频，未发布兼容数据集')
    try:
        with FrameReader(source) as reader:
            for row in rows:
                frame = reader.read(row['images'][key])
                if frame.shape[:2] != (height, width):
                    raise ValueError('相机帧丢失或尺寸不一致')
                writer.write(frame)
    finally:
        writer.release()
    capture = cv2.VideoCapture(str(path))
    try:
        count = 0
        while capture.read()[0]:
            count += 1
        if count != len(rows):
            raise RuntimeError(f'视频帧数不一致：{count} != {len(rows)}')
    finally:
        capture.release()
    value = base64.b64encode(path.read_bytes()).decode('ascii')
    path.unlink()
    return value


def export(source, output, min_frames=2, max_gap=.1, plan=False):
    selected, skipped = select_segments(source, min_frames, max_gap)
    manifest = {'schema': 'dagger_teleop_compatible_v1', 'complete': False,
                'source': str(source.resolve()), 'human_only': True,
                'pose_source': 'FK of sent joints, as original teleop publisher',
                'joint_units': 'radians', 'gripper_source': 'hardware encoder',
                'excluded': ['model frames', 'pause intervals', 'return-home motion'],
                'segments': [], 'skipped': skipped}
    for index, (path, meta, rows) in enumerate(selected):
        manifest['segments'].append({'directory': f'episode{index:04d}',
            'source_episode': str(path.resolve()), 'source_frame_indices': [r['index'] for r in rows],
            'source_timestamps': [r['timestamp'] for r in rows],
            'generation': rows[0]['generation'], 'frames': len(rows), 'task': meta['task'],
            'robot_anchor_pose': meta.get('robot_anchor_pose'),
            'timing': segment_timing(rows, meta['fps'])})
    if plan:
        return manifest
    if not selected:
        print('没有已审核接受的连续人工段；未创建导出目录。')
        return manifest
    if output.exists():
        saved = output / 'teleop_manifest.json'
        if saved.is_file():
            previous = json.loads(saved.read_text())
            if previous.get('complete') and previous.get('segments') == manifest['segments']:
                return previous
        raise FileExistsError(f'不覆盖已存在的数据：{output}')
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=output.name + '.tmp-', dir=output.parent))
    try:
        for item, (path, meta, rows) in zip(manifest['segments'], selected):
            folder = temporary / item['directory']
            folder.mkdir()
            eef, joint = teleop_arrays(rows)
            with h5py.File(folder / 'data.hdf5', 'w') as data:
                write_teleop_fields(data, eef, joint, meta['task'],
                                    output / item['directory'] / 'instructions.json')
                for key, legacy_name in CAMERAS.items():
                    data.create_dataset('cameraColor/' + legacy_name,
                        data=encoded_video(path, rows, key, meta['fps'], folder))
            (folder / 'instructions.json').write_text(json.dumps({'instruction': meta['task']}, ensure_ascii=False)+'\n')
            # Keep timing and DAgger labels outside the legacy HDF5 contract.
            (folder / 'dagger_provenance.json').write_text(json.dumps(item, ensure_ascii=False, indent=2)+'\n')
        manifest['complete'] = True
        (temporary / 'teleop_manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+'\n')
        temporary.rename(output)
    except BaseException:
        shutil.rmtree(temporary)
        raise
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=Path('/home/user/pika_data/dagger'))
    parser.add_argument('--episode', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--min-frames', type=int, default=2)
    parser.add_argument('--max-gap', type=float, default=.1)
    parser.add_argument('--plan', action='store_true')
    parser.add_argument('--report', type=Path)
    args = parser.parse_args()
    source = args.episode or args.source
    if source is None:
        parser.error('需要 --episode 或 --source')
    output = args.output or (source / 'teleop')
    manifest = export(source, output, args.min_frames, args.max_gap, args.plan)
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        with args.report.open('x') as report:
            json.dump(manifest, report, ensure_ascii=False, indent=2)
    frames = sum(s['frames'] for s in manifest['segments'])
    print(f'普通遥操兼容数据：{len(manifest["segments"])} 条连续人工段，{frames} 帧；{output}', flush=True)
    if args.plan:
        print('仅预检查，未生成文件。', flush=True)


if __name__ == '__main__':
    main()
