"""Exclusive foot-pedal events. Reader needs device permission; no robot imports."""
import argparse
import errno
from dataclasses import dataclass
import fcntl
import json
import os
from pathlib import Path
import select
import struct
import sys
import time

EVENT = struct.Struct('@llHHi')


def layout(bindings, mode='three'):
    values = {side: tuple(sorted(bindings[side])) for side in ('left', 'middle', 'right')}
    if any(not value for value in values.values()):
        raise ValueError('踏板信号不能为空')
    if mode == 'two':
        if values['left'] == values['middle'] or values['middle'] != values['right']:
            raise ValueError('两键模式需要左踏板信号独立，中、右踏板信号相同；请重新校准')
        return 'two'
    if mode not in ('three', 'single', 'rollout'):
        raise ValueError('未知踏板模式：'+str(mode))
    if len(set(values.values())) == 3:
        return mode
    raise ValueError('三个踏板必须发送不同信号。当前中/右等踏板存在重复信号，无法区分接管和保存；'
                     '请运行 bash ~/dagger_record.sh --pedal-calibrate 重新校准。'
                     '若校准仍重复，须先将设备中、右按键设置成不同键值；未启用控制。')


def action_for(chord, count, bindings, mode='three'):
    layout(bindings, mode)
    chord = tuple(sorted(chord))
    values = {side: tuple(sorted(value)) for side, value in bindings.items()}
    actions = {'left': {1: 'model', 2: 'pause'},
               'middle': {1: 'human', 2: 'quit'},
               'right': {1: 'save_success', 2: 'save_failure'}}
    if mode == 'single':
        actions = {'left': {1: 'toggle_model'}, 'middle': {1: 'human'},
                   'right': {1: 'save_success'}}
    if mode == 'rollout':
        actions = {'left': {1: 'start_or_fail'}, 'middle': {1: 'toggle_human'},
                   'right': {1: 'save_success'}}
    if mode == 'two':
        actions = {'left': {1: 'model', 2: 'pause'},
                   'middle': {1: 'human', 2: 'save_success'},
                   'right': {1: 'human', 2: 'save_success'}}
    for side, signal in values.items():
        if chord == signal:
            return actions[side].get(count, 'unknown')
    return 'unknown'


@dataclass(frozen=True)
class Tap:
    chord: tuple
    pressed_at: float
    released_at: float


class Clicks:
    """Wait for a quiet double-click window before any single-click action."""
    def __init__(self, window=.45):
        if not .15 <= window <= 1.:
            raise ValueError('双踩间隔必须在 0.15 到 1 秒之间')
        self.window = window
        self.tap = None
        self.count = 0
        self.invalid = False

    def add(self, tap):
        if self.tap is not None:
            if tap.chord != self.tap.chord or tap.pressed_at-self.tap.released_at > self.window:
                self.invalid = True
        self.tap = tap
        self.count += 1

    def finish(self, now, active=False):
        if active or self.tap is None or now-self.tap.released_at < self.window:
            return None
        result = (self.tap.chord, 0 if self.invalid else self.count)
        self.tap, self.count, self.invalid = None, 0, False
        return result


class Chords:
    """Pause on the first press; dispatch once after release, without repeat."""
    def __init__(self):
        self.down = set()
        self.seen = set()
        self.started = None
        self.released = None

    def feed(self, code, value, now):
        first = value == 1 and not self.seen
        if value == 1:
            if first:
                self.started = now
            self.down.add(code)
            self.seen.add(code)
            self.released = None
        elif value == 0:
            self.down.discard(code)
            if self.seen and not self.down:
                self.released = now
        return first

    def finish(self, now):
        if self.released is None or now - self.released < .08:
            return None
        result = Tap(tuple(sorted(self.seen)), self.started, self.released)
        self.__init__()
        return result


def describe(kind):
    if kind == 'rollout':
        return ('三键单踩：左 Enter=待机开始推理/采集中结束并标记失败；'
                '中 H=人工接管/再踩恢复推理；右 B=结束并标记成功。松开触发，不使用双踩或长踩。')
    if kind == 'single':
        return ('三键单踩：左 Enter=开始/暂停推理，中 H=人工接管，右 B=结束并成功保存本条、生成轨迹图；'
                '松开即触发，不使用双踩或长踩。')
    if kind == 'calibrating_two':
        return '两键模式：依次单踩左、中并松开；右踏板与中踏板共用功能。'
    if kind == 'calibrating':
        return '依次单踩左、中、右并松开，读取各自信号。'
    if kind == 'two':
        return ('两键模式。左：单踩模型运行，双踩暂停；中或右：单踩人工接管，'
                '双踩本条成功保存。双踩间隔半秒内；不使用长踩。')
    return ('左：单踩模型运行，双踩暂停；中：单踩人工接管，双踩保存退出；'
            '右：单踩成功保存，双踩失败保存。双踩间隔半秒内；不使用长踩。')


def emit(**event):
    print(json.dumps(event, ensure_ascii=False), flush=True)


def read_input_events(fd, device):
    """A nonblocking read race is not a disconnect; EOF/device loss still is."""
    try:
        data = os.read(fd, EVENT.size * 64)
    except (BlockingIOError, InterruptedError):
        return None
    except OSError as exc:
        raise OSError(exc.errno, f'{device}: {exc.strerror}') from exc
    if not data:
        raise RuntimeError(f'脚踏断开：{device} 返回EOF')
    if len(data) % EVENT.size:
        raise RuntimeError(f'脚踏输入数据长度异常：{device}, bytes={len(data)}')
    return data


def reader(config_path, calibrate=False, on_ready=None):
    cfg = json.loads(config_path.read_text())
    pedal = cfg['pedal']
    mode = pedal.get('mode', 'three')
    expected = tuple(int(v, 16) for v in (pedal['vendor'], pedal['product']))
    opened = {}
    lock = open('/tmp/umi-dagger-pedal.lock', 'w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    try:
        ports = set()
        for event in sorted(Path('/sys/class/input').glob('event*')):
            device = event/'device'
            try:
                identity = tuple(int((device/'id'/k).read_text().strip(), 16)
                                 for k in ('vendor', 'product'))
            except (OSError, ValueError):
                continue
            if identity != expected:
                continue
            phys = (device/'phys').read_text().strip()
            ports.add(phys.rsplit('/', 1)[0])
            if len(ports) > 1:
                raise RuntimeError('发现多只相同 USB 设备，请只连接本次三踏板')
            fd = os.open('/dev/input/'+event.name, os.O_RDONLY | os.O_NONBLOCK)
            opened[fd] = event.name
            identity_bytes = bytearray(8)
            fcntl.ioctl(fd, 0x80084502, identity_bytes)  # EVIOCGID
            _, vendor, product, _ = struct.unpack('@HHHH', identity_bytes)
            if (vendor, product) != expected:
                raise RuntimeError('设备重新枚举，请重试')
            fcntl.ioctl(fd, 0x40044590, 1)  # EVIOCGRAB
            fcntl.ioctl(fd, 0x400445a0, struct.pack('@i', time.CLOCK_MONOTONIC))
            held = bytearray(96)
            fcntl.ioctl(fd, (2 << 30) | (96 << 16) | (ord('E') << 8) | 0x18, held)
            if any(held):
                raise RuntimeError('请松开所有踏板后重新运行')
        if not opened:
            raise RuntimeError('没有开放脚踏输入设备，请在桌面终端运行')
        bindings = pedal['bindings']
        kind = ('calibrating_two' if mode == 'two' else 'calibrating') if calibrate else layout(bindings, mode)
        if on_ready is not None:
            on_ready()
        emit(event='ready', layout=kind, message=describe(kind))
        tracker = Chords()
        clicks = None if mode in ('single', 'rollout') else Clicks(pedal.get('double_click_seconds', .45))
        steps = iter(('left', 'middle') if mode == 'two' else ('left', 'middle', 'right'))
        side = next(steps) if calibrate else None
        learned = {}
        if side:
            emit(event='prompt', side=side)

        def complete_tap(tap):
            nonlocal side
            if tap is None:
                return False
            if calibrate:
                learned[side] = list(tap.chord)
                emit(event='learned', side=side, chord=list(tap.chord))
                side = next(steps, None)
                if side:
                    emit(event='prompt', side=side)
                else:
                    if mode == 'two':
                        learned['right'] = list(learned['middle'])
                    kind = layout(learned, mode)
                    emit(event='calibrated', bindings=learned, layout=kind)
                    return True
            else:
                if mode in ('single', 'rollout'):
                    emit(event='action', action=action_for(tap.chord, 1, bindings, mode),
                         chord=list(tap.chord), clicks=1, pressed_at=tap.pressed_at)
                else:
                    clicks.add(tap)
            return False

        while True:
            try:
                ready, _, _ = select.select([*opened, sys.stdin.fileno()], [], [], .02)
            except InterruptedError:
                continue
            if sys.stdin.fileno() in ready:
                # The non-root parent owns this pipe; its exit releases grabs.
                if not os.read(sys.stdin.fileno(), 1):
                    return
                ready.remove(sys.stdin.fileno())
            for fd in ready:
                data = read_input_events(fd, opened[fd])
                if data is None:
                    continue
                for offset in range(0, len(data), EVENT.size):
                    sec, usec, typ, code, value = EVENT.unpack_from(data, offset)
                    timestamp = sec + usec * 1e-6
                    if typ == 0 and code == 3:
                        raise RuntimeError(f'脚踏输入丢失：{opened[fd]} SYN_DROPPED（内核事件队列溢出），采集已暂停')
                    if typ == 1:
                        if complete_tap(tracker.finish(timestamp)):
                            return
                        if tracker.feed(code, value, timestamp):
                            emit(event='down', pressed_at=timestamp)
            now = time.monotonic()
            if complete_tap(tracker.finish(now)):
                return
            result = clicks.finish(now, active=bool(tracker.seen)) if clicks is not None else None
            if result is not None:
                chord, count = result
                emit(event='action', action=action_for(chord, count, bindings, mode),
                     chord=list(chord), clicks=count)
    finally:
        for fd in opened:
            try:
                fcntl.ioctl(fd, 0x40044590, 0)
            except OSError:
                pass
            os.close(fd)
        lock.close()


def recoverable_device_error(exc, reconnecting=False):
    if isinstance(exc, OSError) and exc.errno in (errno.ENODEV, errno.EIO, errno.ENOENT):
        return True
    message = str(exc)
    markers = ('脚踏断开', '设备重新枚举', '脚踏输入丢失')
    if reconnecting:
        markers += ('没有开放脚踏输入设备', '请松开所有踏板')
    return any(marker in message for marker in markers)


def wait_reconnect():
    """Wait briefly, but leave immediately when the non-root owner exits."""
    ready, _, _ = select.select([sys.stdin.fileno()], [], [], .5)
    return not ready or bool(os.read(sys.stdin.fileno(), 1))


def reader_with_reconnect(config_path, calibrate=False):
    disconnected = False
    def connected():
        nonlocal disconnected
        disconnected = False
    while True:
        try:
            reader(config_path, calibrate, on_ready=connected)
            return
        except Exception as exc:
            if calibrate or not recoverable_device_error(exc, disconnected):
                raise
            if not disconnected:
                emit(event='disconnected', reason=str(exc))
                disconnected = True
            # reader() has released every fd and its lock. Rediscover the
            # configured USB identity; never reuse stale /dev/input/eventN.
            if not wait_reconnect():
                return


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--calibrate', action='store_true')
    args = parser.parse_args()
    try:
        reader_with_reconnect(args.config, args.calibrate)
    except KeyboardInterrupt:
        pass
    except Exception as exc:
        emit(event='fault', reason=str(exc))
        sys.exit(1)
