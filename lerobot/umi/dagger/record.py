#!/usr/bin/env python3
"""UMI document-style DAgger collection; starts paused with no robot writes."""
import argparse
import fcntl
import json
import math
import os
import queue
import re
import subprocess
import ssl  # Load this interpreter's OpenSSL before ROS DDS loads system SSL.
import sys
import tempfile
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import rclpy
import zmq

from core import (CAMERAS, EpisodeWriter, GripperSlew, Mode, ModelHeightGuard,
                  delta_action, limit_target, pose_matrix, pose_vector, start_pose_error)
from hardware import Robot, Sensors, check_image_conversion
from model_motion import ModelMotion
from return_home import run_home
from pedals import describe, layout
from plot_review import PlotReview

HERE = Path(__file__).resolve().parent


class PedalInput:
    """Only the evdev reader runs with sudo; model/control remain the user."""
    def __init__(self, config_path, events, calibrate=False):
        self.events = events
        self.ready = threading.Event()
        self.stopped = threading.Event()
        self.error = None
        self.recovering = False
        self.message = None
        self.learned = None
        self.calibrate = calibrate
        self.ignore_inputs = False
        self.ignore_before = 0.
        command = ['sudo', '-n', '/usr/bin/python3', '-u', str(HERE/'pedals.py'),
                   '--config', str(config_path)]
        if calibrate:
            command.append('--calibrate')
        self.process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        text=True, bufsize=1)
        self.thread = threading.Thread(target=self._read, daemon=True)
        self.thread.start()

    def _read(self):
        try:
            for line in self.process.stdout:
                event = json.loads(line)
                kind = event['event']
                if kind in ('down', 'action') and (self.ignore_inputs or
                        event.get('pressed_at', time.monotonic()) < self.ignore_before):
                    continue
                if kind == 'ready':
                    self.message = event['message']
                    if getattr(self, 'recovering', False):
                        self.ignore_before = time.monotonic()
                        # Keep the fault latched until the control loop has
                        # paused and acknowledged this recovery. A fast USB
                        # reset must not be missed by an in-progress home.
                        self.recovering = False
                        self.events.put('@pedal:reconnected')
                    self.ready.set()
                elif kind == 'disconnected':
                    self.error = event['reason']
                    self.recovering = True
                    self.ignore_before = time.monotonic()
                    # Cancel buffered presses from the lost device. Preserve
                    # faults, reconnect messages and non-pedal commands.
                    preserved = []
                    while True:
                        try:
                            queued = self.events.get_nowait()
                        except queue.Empty:
                            break
                        if (not queued.startswith('@pedal:') or queued.startswith(
                                ('@pedal:fault:', '@pedal:disconnected:', '@pedal:reconnected'))):
                            preserved.append(queued)
                    for queued in preserved:
                        self.events.put(queued)
                    self.events.put('@pedal:disconnected:'+self.error)
                elif kind == 'down':
                    if not self.calibrate:
                        self.events.put('@pedal:down')
                elif kind == 'action':
                    print(f"[踏板] {event['action']}，踩 {event['clicks']} 次，信号 {event['chord']}", flush=True)
                    self.events.put('@pedal:'+event['action'])
                elif kind == 'fault':
                    raise RuntimeError(event['reason'])
                elif kind == 'prompt':
                    label = {'left':'左', 'middle':'中', 'right':'右'}[event['side']]
                    print(f'请单踩【{label}踏板】后完全松开。', flush=True)
                elif kind == 'learned':
                    print(f"已识别 {event['side']}：{event['chord']}", flush=True)
                elif kind == 'calibrated':
                    self.learned = event['bindings']
            if not self.stopped.is_set() and not self.learned:
                raise RuntimeError('踏板读取程序已退出')
        except Exception as exc:
            self.error = str(exc)
            self.events.put('@pedal:fault:'+self.error)
        finally:
            self.ready.set()

    def wait_ready(self):
        if not self.ready.wait(10):
            raise RuntimeError('踏板启动超时')
        if self.error or not self.message:
            raise RuntimeError('踏板无法启动：'+str(self.error))
        print('踏板已就绪：'+self.message, flush=True)

    def close(self):
        self.stopped.set()
        if self.process.stdin:
            self.process.stdin.close()
        try:
            self.process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            self.process.terminate()
            self.process.wait(timeout=3)
        self.thread.join(timeout=2)
        self.process.stdout.close()


def pedal_test(config_path, calibrate=False):
    events = queue.Queue()
    cfg = json.loads(config_path.read_text())
    mode = cfg['pedal'].get('mode', 'three')
    expected_actions = ({'start_or_fail', 'toggle_human', 'save_success'} if mode == 'rollout' else
                        {'toggle_model', 'human', 'save_success'} if mode == 'single' else
                        {'model', 'pause', 'human', 'save_success'} if mode == 'two' else set())
    passed = set()
    reader = PedalInput(config_path, events, calibrate)
    try:
        reader.wait_ready()
        print('踏板校准，不启动机械臂。' if calibrate else
              ('踏板测试，不启动机械臂；依次单踩左、中、右，三项通过后自动退出。' if mode in ('single', 'rollout') else
               '踏板测试，不启动机械臂；依次测试左单踩、左双踩、中单踩、中双踩，四项通过后自动退出。'
               if mode == 'two' else '踏板测试，不启动机械臂；测试单踩和双踩，中踏板双踩退出。'), flush=True)
        while True:
            if reader.error:
                raise RuntimeError(reader.error)
            if calibrate and reader.learned:
                cfg = json.loads(config_path.read_text())
                cfg['pedal']['bindings'] = reader.learned
                kind = layout(reader.learned, mode)
                temporary = config_path.with_suffix('.tmp')
                temporary.write_text(json.dumps(cfg, ensure_ascii=False, indent=2)+'\n')
                temporary.replace(config_path)
                print('校准已保存：'+describe(kind), flush=True)
                return
            try:
                key = events.get(timeout=.1)
            except queue.Empty:
                continue
            if key == '@pedal:quit':
                return
            if not calibrate and key.startswith('@pedal:'):
                action = key[len('@pedal:'):]
                if action in expected_actions:
                    passed.add(action)
                    print(f'踏板测试已通过 {len(passed)}/{len(expected_actions)} 项。', flush=True)
                    if passed == expected_actions:
                        print('踏板功能测试通过，未连接机械臂或模型。', flush=True)
                        return
    finally:
        reader.close()


class HumanOnlyModel:
    human_only = True

    def __init__(self):
        self.requests = queue.Queue(maxsize=1)
        self.replies = queue.Queue()

    def start_thread(self):
        pass

    def close(self):
        pass


class ModelProcess:
    def __init__(self, config_path, cfg, session):
        self.temporary = tempfile.TemporaryDirectory(prefix="umi-dagger-")
        root = Path(self.temporary.name)
        self.address = "ipc://" + str(root / "model.sock")
        self.ready = root / "ready.json"
        logs = Path(cfg.get('runtime_log_dir', '/home/user/pika_logs/dagger'))
        logs.mkdir(parents=True, exist_ok=True)
        self.log_path = logs / ("model-" + datetime.now().strftime("%Y%m%d-%H%M%S") + ".log")
        self.log = self.log_path.open("w")
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        self.process = subprocess.Popen([cfg["model_python"], "-u", str(HERE / "model_worker.py"),
                                         "--config", str(config_path), "--address", self.address,
                                         "--ready", str(self.ready)], stdout=self.log, stderr=subprocess.STDOUT, env=env)
        self.context = zmq.Context()
        self.requests = queue.Queue(maxsize=1)
        self.replies = queue.Queue()
        self.stop = threading.Event()
        self.thread = None

    def wait_ready(self):
        print(f"正在加载模型，不会启动机械臂运动。日志：{self.log_path}", flush=True)
        start, last = time.monotonic(), 0.
        while not self.ready.exists():
            if self.process.poll() is not None:
                raise RuntimeError(f"Model process exited; see {self.log_path}")
            elapsed = time.monotonic() - start
            if elapsed > 300:
                raise RuntimeError("Model loading timed out")
            if elapsed - last > 15:
                print(f"模型加载中：{elapsed:.0f} 秒", flush=True)
                last = elapsed
            time.sleep(.2)
        ready = json.loads(self.ready.read_text())
        if ready.get('inference_mode') != 'rtc':
            raise RuntimeError('模型进程未启用 RTC；拒绝启动运动')
        print(f"RTC 模型已就绪，完整动作段 {ready['chunk_size']} 步。", flush=True)

    def predict(self, snapshot, state, task, generation, rtc=None):
        socket = self.context.socket(zmq.REQ)
        socket.setsockopt(zmq.LINGER, 0)
        socket.connect(self.address)
        keys = list(CAMERAS)
        request = {"op": "predict", "state": state.tolist(), "task": task,
                   "generation": generation, "camera_keys": keys, "rtc": rtc}
        parts = [json.dumps(request).encode()]
        for key in keys:
            parts.append(np.ascontiguousarray(cv2.resize(snapshot["images"][key], (224, 224), interpolation=cv2.INTER_AREA)).tobytes())
        try:
            socket.send_multipart(parts)
            start = time.monotonic()
            while not socket.poll(100):
                if self.stop.is_set():
                    return None
                if self.process.poll() is not None or time.monotonic() - start > 30:
                    raise RuntimeError("Model inference stopped or timed out")
            reply = socket.recv_json()
            if not reply.get("ok"):
                raise RuntimeError(reply.get("error", "Unknown model error"))
            reply['round_trip_seconds'] = time.monotonic() - start
            return reply
        finally:
            socket.close()

    def start_thread(self):
        def work():
            while not self.stop.is_set():
                try:
                    item = self.requests.get(timeout=.1)
                except queue.Empty:
                    continue
                generation = item[3]
                try:
                    result = self.predict(*item)
                    if result is not None:
                        self.replies.put(result)
                except Exception as exc:
                    self.replies.put({"ok": False, "generation": generation, "error": str(exc)})
        self.thread = threading.Thread(target=work, daemon=True)
        self.thread.start()

    def close(self):
        self.stop.set()
        if self.thread:
            self.thread.join(timeout=2)
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        self.context.term()
        self.log.close()
        self.temporary.cleanup()


def wait_sensors(sensor, cfg, timeout=10., settle_seconds=2.):
    """Bounded startup-only recovery; require fresh data without arming motion."""
    start = time.monotonic()
    fresh_since = None
    last_notice = None
    last_error = None
    while True:
        now = time.monotonic()
        try:
            result = sensor.snapshot(cfg["freshness_seconds"])
            sensor.check_owners()
            if fresh_since is None:
                fresh_since = now
            if now - fresh_since >= settle_seconds:
                return result
        except RuntimeError as exc:
            fresh_since = None
            last_error = str(exc)
            if last_notice is None or now - last_notice >= 2.:
                print(f'等待新鲜传感器数据（未使能运动）：{exc}', flush=True)
                last_notice = now
        if now - start >= timeout:
            raise RuntimeError(f'传感器在 {timeout:g}s 内未稳定恢复；请检查 dagger_start.sh 终端：'
                               f'{last_error or "数据未连续保持新鲜"}')
        time.sleep(.1)


def state_vector(anchor, transform, angle):
    from observation import policy_state
    return policy_state(anchor, transform, angle).astype(np.float32)


def shadow_rtc(model, sensor, robot, cfg):
    """Exercise both cold-start and guided RTC inference without robot writes."""
    _, anchor = robot.query()
    mode = Mode()
    mode.change('model')
    started = time.monotonic()
    context = None
    for _ in range(2):
        snapshot = wait_sensors(sensor, cfg, settle_seconds=0.)
        _, transform = robot.query()
        state = state_vector(anchor, transform, snapshot['gripper']['angle'])
        reply = model.predict(snapshot, state, cfg['default_task'], mode.generation, context)
        if (not reply.get('rtc') or reply.get('generation') != mode.generation
                or reply.get('action_index_before') != 0):
            raise RuntimeError('Shadow inference did not return a matching RTC prediction')
        mode.accept(mode.generation, reply['actions'], reply['raw_actions'], 0)
        context = {'previous_raw': [a.tolist() for a in mode.raw_actions],
                   'inference_delay': 0, 'action_index_before': 0}
    return {'shadow_ok': True, 'seconds': round(time.monotonic()-started, 3),
            'action_shape': list(np.asarray(mode.actions).shape),
            'first_action': mode.actions[0].tolist(), 'motion_enabled': False,
            'inference_mode': 'rtc', 'rtc_guidance_checked': True}


class Session:
    def __init__(self, cfg, sensor, robot, model, directory, operator_id):
        self.cfg, self.sensor, self.robot, self.model = cfg, sensor, robot, model
        self.directory, self.operator_id = directory, operator_id
        self.mode = Mode()
        self.height_guard = ModelHeightGuard(cfg)
        self.height_clip_active = False
        self.writer = None
        self.waiting = None
        self.request_index = None
        self.rtc_latency = 0.
        if cfg.get('inference_mode') != 'rtc':
            raise ValueError('DAgger collection now requires inference_mode=rtc')
        if not np.isfinite(cfg['fps']) or cfg['fps'] <= 0:
            raise ValueError('Invalid RTC control frequency')
        if not isinstance(cfg['rtc']['queue_threshold'], int) or cfg['rtc']['queue_threshold'] < 0:
            raise ValueError('Invalid RTC queue threshold')
        self.keys = queue.Queue()
        self.task = cfg["default_task"]
        self.pending_start = None
        self.startup_retry_target = None
        self.model_motion = None
        self.model_gripper = None
        self.model_action_seconds = 1. / cfg['fps']
        self.model_action_started = None
        self.deferred_model_reply = None
        self.model_query_seconds = 0.
        self.last_saved_path = None
        self.pedal_phase_before_press = None
        self.command_pose = None
        self.last_control = time.monotonic()
        self.record_reference_pose = None
        self.next_frame_time = 0.
        self.next_owner_check = 0.
        self.pedal = None
        self.plot_review = None
        self.model.start_thread()

    def rollout_controls(self):
        return self.cfg.get('input_device') == 'pedal' and self.cfg['pedal'].get('mode') == 'rollout'

    def keyboard(self):
        while True:
            try:
                command = input().strip()
            except EOFError:
                if self.cfg.get('input_device') != 'pedal':
                    self.keys.put("q")
                return
            if self.pending_start is not None:
                self.keys.put('@task:' + command)
            elif (self.rollout_controls() and command.lower() != 'q'
                  and self.cfg.get('task_prompt', {}).get('scope', 'episode') != 'session'):
                if command:
                    self.keys.put('@idle_task:' + command)
                else:
                    self.keys.put('@pedal:start_or_fail')
            elif self.cfg.get('input_device') != 'pedal' or command.lower() == 'q':
                self.keys.put(command)

    def request_start(self, target):
        """Ask once per episode, using the existing sole stdin reader thread."""
        if (self.cfg.get('task_prompt', {}).get('enabled', False)
                and self.cfg['task_prompt'].get('scope', 'episode') != 'session'
                and not self.rollout_controls()):
            self.pending_start = target
            print(f'请输入本次采集的任务指令（键盘Enter确认；直接键盘Enter或左踏板Enter跳过，沿用：{self.task}）：',
                  end='', flush=True)
            return
        self.start_episode()
        if target != 'keyboard':
            try:
                self.change(target)
            except Exception:
                self.startup_retry_target = target
                raise
            self.startup_retry_target = None

    def accept_task_input(self, text):
        if self.pending_start is None:
            return
        target, self.pending_start = self.pending_start, None
        selected = text.strip() or self.task
        if not selected:
            raise ValueError('任务指令不能为空')
        self.task = selected
        print(f'\n本条任务指令：{self.task}', flush=True)
        self.start_episode()
        if target != 'keyboard':
            self.change(target)

    def prompt(self):
        if self.plot_review is not None:
            print('看图流程：二维图 → 左Enter → 三维图 → 左Enter关闭 → 再踩左Enter开始下一条。', flush=True)
            return
        if self.cfg.get('input_device') == 'pedal':
            print(f"\n免键盘采集，序号 {self.operator_id}。", flush=True)
            print(f"当前任务指令：{self.task}", flush=True)
            pedal_cfg = self.cfg['pedal']
            print(describe(layout(pedal_cfg['bindings'], pedal_cfg.get('mode', 'three'))), flush=True)
            if self.cfg.get('return_home', {}).get('enabled', False):
                print('Enter失败结束或B成功结束后保存并自动回零；回零不记录。', flush=True)
            if self.rollout_controls():
                print('当前待机：左Enter单踩直接开始推理；采集中Enter结束失败、H切换人工/模型、B结束成功。', flush=True)
                if self.cfg.get('task_prompt', {}).get('enabled', False):
                    if self.cfg['task_prompt'].get('scope') == 'session':
                        print('本次任务沿用启动时输入的指令；后续条目不再询问。', flush=True)
                    else:
                        print('请输入下一条任务指令（可留空沿用；键盘回车设置，左踏板Enter直接开始）。', flush=True)
                return
            if self.last_saved_path is not None and not getattr(self.model, 'human_only', False):
                print('下一条：摆好物品后，左Enter准备推理采集，或中H准备人工采集；'
                      '任务指令可直接Enter跳过。不用重新加载模型。', flush=True)
            if getattr(self.model, 'human_only', False):
                print('当前暂停。人工测试：中单踩跟随，左单踩暂停，右单踩结束保存。', flush=True)
            else:
                print('当前暂停。左单踩准备推理采集，按提示输入任务或直接Enter沿用；'
                      '运行中左踩暂停、中踩接管、右踩结束保存。', flush=True)
            return
        print(f"\n当前任务：{self.task}", flush=True)
        print("放好采集器后按回车准备新记录，按提示输入任务或回车沿用。输入 q 退出。", flush=True)

    def pause(self, reason="operator"):
        self.mode.change("paused")
        self.model_motion = None
        self.model_action_started = None
        self.deferred_model_reply = None
        self.height_guard.reset()
        self.height_clip_active = False
        self.waiting = None
        self.request_index = None
        self.rtc_latency = 0.
        while True:
            try:
                self.model.requests.get_nowait()
            except queue.Empty:
                break
        self.last_frame_time = time.monotonic()
        self.robot.pause()
        if self.writer:
            self.writer.event("pause", reason=reason, generation=self.mode.generation)
        print(f"已暂停：{reason}。" + ('松开踏板后按踏板操作。' if self.cfg.get('input_device') == 'pedal'
                                  else 'm=模型，h=人工纠正，回车=保存结束，q=退出'), flush=True)

    def finish(self, reason, outcome="unreviewed"):
        self.pause(reason)
        self.startup_retry_target = None
        self.pending_start = None
        if reason == 'shutdown' and self.plot_review is not None:
            self.plot_review.close()
            self.plot_review = None
        if self.writer:
            writer, self.writer = self.writer, None
            writer.metadata["outcome"] = outcome
            writer.metadata['outcome_confirmed'] = reason == 'operator' and outcome in ('success', 'failure')
            if reason == 'pedal' and self.rollout_controls() and outcome in ('success', 'failure'):
                writer.metadata['outcome_confirmed'] = True
                writer.metadata['outcome_annotation'] = {
                    'source': 'pedal_b_success' if outcome == 'success' else 'pedal_enter_failure',
                    'time_unix': time.time()}
            writer.event("outcome", outcome=outcome)
            path = writer.close(reason)
            self.last_saved_path = path
            compact = self.cfg.get('storage_format') == 'umi_dagger_teleop_v2'
            if compact:
                try:
                    from episode_storage import finalize
                    finalize(path)
                    print('已保存原遥操字段HDF5；视频/逐帧记录均在HDF5内，外部中间文件已清理。', flush=True)
                except Exception as exc:
                    print(f'HDF5整理未完成，原始文件全部保留，可离线恢复：{exc}', flush=True)
            elif self.cfg.get('embed_camera_videos', False):
                try:
                    from pack_media import pack
                    pack(path)
                    print('相机视频已内嵌HDF5，外部MP4已清理。', flush=True)
                except Exception as exc:
                    print(f'视频封装未完成，保留外部文件；数据不会删除：{exc}', flush=True)
            confirmation = ('；任务结果待独立确认' if compact and not writer.metadata['outcome_confirmed'] else '')
            print(f"已保存 {writer.count} 帧，结束标记 {outcome}{confirmation}：{path}", flush=True)
            print(f'数据文件：{path / "data.hdf5"}', flush=True)
            compatibility = self.cfg.get('teleop_export', {})
            if writer.count and (compatibility.get('enabled', False) or
                                 (compact and writer.metadata.get('correction_frames', 0))):
                try:
                    from review_corrections import create_review
                    review_path = create_review(path)
                    if compatibility.get('enabled', False):
                        args = [sys.executable, str(HERE / 'export_teleop.py'), '--episode', str(path),
                                '--min-frames', str(compatibility.get('min_frames', 2)),
                                '--max-gap', str(compatibility.get('max_gap_seconds', .1))]
                        subprocess.Popen(args, start_new_session=True)
                    location = str(review_path) + (':/dagger/review_json' if review_path.name == 'data.hdf5' else '')
                    print(f'片段审核信息：{location}；接受后导出训练数据。', flush=True)
                except Exception as exc:
                    print(f'普通遥操导出未完成，可运行dagger_process.sh重试；原始记录已保存，继续回零流程：{exc}', flush=True)
            # Show interactive plots AFTER home so visible Enter controls are
            # never discarded by the home input gate.
            try:
                if (writer.count and reason in ('pedal', 'operator') and
                        self.cfg.get('return_home', {}).get('enabled', False)):
                    self.return_home(path)
            finally:
                if compact and self.cfg.get('write_dataset_index', True):
                    try:
                        from episode_storage import rebuild_index
                        rebuild_index(path.parent)
                    except Exception as exc:
                        print(f'数据已保存，汇总索引暂未更新：{exc}', flush=True)
                if writer.count and self.cfg.get('visualization', {}).get('enabled', False):
                    viewer = HERE / 'visualize_episode.py'
                    show = self.cfg['visualization'].get('show_windows', True) and reason != 'shutdown'
                    save_plots = self.cfg['visualization'].get('save_plots', False)
                    try:
                        if show and self.cfg.get('input_device') == 'pedal':
                            self.plot_review = PlotReview(path, viewer, save_plots=save_plots)
                            print('先显示二维图；左Enter关闭后显示三维图，再踩关闭；第三次才开始下一条。', flush=True)
                        elif show or save_plots:
                            args = ([sys.executable, str(viewer), str(path)] + (['--show'] if show else [])
                                    + (['--save-plots'] if save_plots else []))
                            subprocess.Popen(args, start_new_session=True)
                        print('轨迹图仅显示，不保存PNG。' if not save_plots else f'轨迹图保存至：{path / "plots"}', flush=True)
                    except OSError as exc:
                        print(f'绘图启动失败，数据已保存：{exc}', flush=True)

    def return_home(self, path):
        home = self.cfg['return_home']
        command = home['command']
        expected = np.asarray(home['expected_joints_deg'], dtype=float)
        tolerance = float(home['tolerance_deg'])
        timeout = float(home['timeout_seconds'])
        if (not isinstance(command, list) or not command or
                any(not isinstance(item, str) or not item for item in command) or
                expected.shape != (7,) or not np.isfinite(expected).all() or
                not 0 < tolerance <= 2. or not 1 <= timeout <= 120):
            raise ValueError('自动回零配置无效；数据已保存，未执行回零')
        backend = home.get('backend', 'external')
        audit = {'started_unix': time.time(), 'command': command, 'backend': backend, 'status': 'running',
                 'note': 'Return-home motion is excluded from episode frames.'}
        from episode_storage import save_home_report
        save_home_report(path, audit)
        print('数据已保存，开始自动回零；回零轨迹不记录。期间踏板操作不排队，'
              '完成后保持暂停。', flush=True)
        if self.pedal is not None:
            self.pedal.ignore_inputs = True
        released = False
        try:
            stop_requested = lambda: self.pedal is not None and bool(self.pedal.error)
            if backend == 'existing_connection':
                self.robot.home_on_existing_connection(expected, timeout, stop_requested)
            elif backend == 'external':
                self.robot.release_for_return_home()
                released = True
                try:
                    run_home(command, timeout, stop_requested)
                finally:
                    if released:
                        self.robot.reconnect_query()
            else:
                raise ValueError('Unknown return-home backend')
            joints, _ = self.robot.query()
            if np.shape(joints) != (7,) or not np.isfinite(joints).all():
                raise RuntimeError('回零后读到无效关节位置；数据已保存，保持暂停')
            error = float(np.max(np.abs(joints - expected)))
            audit.update(measured_joints_deg=joints.tolist(), max_error_deg=error)
            if error > tolerance:
                raise RuntimeError(f'回零后位置未达标：最大关节误差{error:.2f}°，保持暂停；数据已保存')
            audit['status'] = 'complete'
            print(f'自动回零完成，最大关节误差{error:.2f}°。等待下一条；模型保留。', flush=True)
        except BaseException as exc:
            audit.update(status='failed', error=str(exc))
            raise
        finally:
            audit['finished_unix'] = time.time()
            save_home_report(path, audit)
            if self.pedal is not None:
                self.pedal.ignore_before = time.monotonic()
                self.pedal.ignore_inputs = False
            # Preserve device faults, but never replay starts/takeovers pressed
            # during home. A pedal held during home is rejected by pressed_at.
            faults = []
            while not self.keys.empty():
                key = self.keys.get_nowait()
                if key.startswith(('@pedal:fault:', '@pedal:disconnected:', '@pedal:reconnected')):
                    faults.append(key)
            for key in faults:
                self.keys.put(key)
            self.pedal_phase_before_press = None

    def start_episode(self):
        snapshot = self.sensor.snapshot(self.cfg["freshness_seconds"])
        self.sensor.check_owners()
        _, self.anchor = self.robot.query()
        self.command_pose = self.anchor.copy()
        self.filter = GripperSlew(snapshot["gripper"]["angle"], self.cfg["gripper_speed_rad_s"], self.cfg["gripper_deadband_rad"])
        self.writer = EpisodeWriter(self.directory, {
            "schema": "umi_dagger_v1", "task": self.task, "operator_id": self.operator_id,
            "collection_stage": self.cfg.get('collection_stage', 'dagger'),
            "hdf5_only": self.cfg.get('hdf5_only', False),
            "write_dataset_index": self.cfg.get('write_dataset_index', True),
            "training_contract": "original_teleop_hdf5_and_next_frame_actions",
            "policy_state_contract": "sent_fk_and_hardware_encoder_v1",
            "teleop_export_folder": "teleop",
            "checkpoint": self.cfg["checkpoint"], "fps": self.cfg["fps"], "config": self.cfg,
            "collection_mode": 'human_only' if getattr(self.model, 'human_only', False) else 'dagger',
            "robot_anchor_pose": pose_vector(self.anchor).tolist(),
            "camera_topics": CAMERAS,
            "image_storage": self.cfg.get('image_storage', 'jpeg'),
            "image_encoding": ('MP4 mp4v; frame-indexed RGB snapshots, original sensor resolution'
                               if self.cfg.get('image_storage') == 'video' else 'JPEG RGB snapshot'),
        })
        start_reference = self.cfg.get('start_reference')
        if start_reference:
            distance, angle = start_pose_error(self.anchor, pose_matrix(start_reference['pose']))
            mismatch = (distance > start_reference['position_tolerance_m']
                        or angle > start_reference['rotation_tolerance_deg'])
            self.writer.event('start_pose_check', distance_m=distance, rotation_deg=angle,
                              mismatch=mismatch, reference=start_reference)
            print(f'新条目起点：位置偏差={distance * 1000:.1f}mm，姿态偏差={angle:.1f}°。'
                  + ('与回原位参考差异较大；开始本条前请确认任务起点。' if mismatch
                     else '在回原位参考容差内。'), flush=True)
        self.mode.change("paused")
        self.waiting = None
        self.last_frame_time = time.monotonic()
        print(f"记录已建立：{self.writer.path}；当前暂停，不发送运动命令。")
        if self.cfg.get('input_device') != 'pedal':
            print("m 回车=模型，h 回车=人工纠正，p 回车=暂停；s 回车=成功保存，f 回车=失败保存。", flush=True)
            print("直接回车=结果未审核并保存；q 回车=保存退出。", flush=True)

    def change(self, target):
        self.pause("切换控制模式")
        if target == 'model' and getattr(self.model, 'human_only', False):
            raise RuntimeError('当前为人工跟随测试，未加载模型；H开始跟随，Enter结束失败、B结束成功')
        self.sensor.check_owners()
        self.sensor.snapshot(self.cfg["freshness_seconds"])
        self.robot.enable(target)
        snapshot = self.sensor.snapshot(self.cfg["freshness_seconds"])
        measured_q, transform = self.robot.query()
        # Every handover starts from measured hardware state, never an old target.
        self.command_pose = transform.copy()
        self.record_reference_pose = transform.copy()
        self.next_frame_time = 0.
        self.filter.value = snapshot["gripper"]["angle"]
        self.model_gripper = snapshot['gripper']['angle']
        self.hand_anchor = snapshot["hand_pose"].copy()
        self.human_robot_anchor = transform.copy()
        self.mode.change(target)
        if target == 'model' and self.cfg.get('model_execution', {}).get('mode') == 'cumulative_interpolated':
            self.model_motion = ModelMotion(self.robot.kinematics, transform, measured_q, self.cfg)
            self.model_action_seconds = (self.model_motion.min_steps * self.model_motion.period)
            print('模型执行：完整累积目标、100Hz关节插值；动作完整下发后才推进RTC，'
                  '插值期间可踏板接管。', flush=True)
        self.last_control = time.monotonic()
        if target == 'human':
            method = '原遥操工作线程' if self.cfg['human_control'].get('mode') == 'original' else (
                '直接跟随' if self.cfg['human_control'].get('mode') == 'teleop' else '连续控制')
            print(f'人工{method} {self.cfg["human_control"]["hz"]:g}Hz，图像/数据记录 '
                  f'{self.cfg["fps"]:g}Hz。', flush=True)
        self.writer.event("mode", phase=target, generation=self.mode.generation,
                          robot_pose=pose_vector(transform).tolist(), hand_pose=pose_vector(self.hand_anchor).tolist())
        if target == 'human' and self.cfg['human_control'].get('mode') == 'original':
            self.robot.start_original_teleop(self.sensor, self.writer, self.mode.generation,
                self.anchor, transform, self.hand_anchor, measured_q)
            print('已接入原遥操 _ik_worker：运动线程独立运行，观测与写盘不进入发送路径。', flush=True)
            if self.cfg['human_control'].get('bounded_ik', False):
                print('人工逆解优化：每个目标最多两次数值求解，总预算28ms；'
                      '完整目标困难时尝试半步，随后处理最新手持位置。', flush=True)
        if self.cfg.get('input_device') == 'pedal':
            if self.rollout_controls():
                print('模型运行中：H人工接管，Enter结束并标记失败，B结束并标记成功。' if target == 'model'
                      else '人工纠正中，已重新锚定：再踩H恢复推理，Enter结束失败，B结束成功。', flush=True)
            else:
                print('模型运行中。左单踩暂停，中单踩人工接管，右单踩结束保存。' if target == 'model'
                      else '人工纠正中，已重新锚定。左单踩交回模型，右单踩结束保存。', flush=True)
        else:
            print("模型运行中。h 回车=人工接管，p 回车=暂停，回车=结束。" if target == "model"
                  else "人工纠正中，已重新锚定相对起点。m 回车=交回模型，p 回车=暂停，回车=结束。", flush=True)

    def pedal_action(self, action):
        if action.startswith('disconnected:'):
            self.pedal_phase_before_press = None
            self.pause('踏板连接丢失，等待重新连接')
            print('踏板底层原因：' + action.partition(':')[2], flush=True)
            print('模型与已保存数据保留，不退出。请连接踏板并松开所有按键；'
                  '恢复后需要重新踩踏，不自动启动运动。', flush=True)
            return True
        if action == 'reconnected':
            self.pedal_phase_before_press = None
            self.pause('踏板已恢复，等待新的踩踏操作')
            if self.pedal is not None:
                self.pedal.error = None
            if self.plot_review is not None:
                print('模型已保留：Enter继续关闭当前图，两图关闭后再踩Enter开始下一条。', flush=True)
            elif self.writer is None:
                print('模型已保留：左Enter单踩开始下一条，不重新加载模型。', flush=True)
            else:
                print('本条数据仍保留：H进入人工控制，Enter结束失败，B结束成功。', flush=True)
            return True
        if self.pedal is not None and self.pedal.error and not action.startswith('fault:'):
            self.pedal_phase_before_press = None
            self.pause('踏板连接尚未恢复，忽略旧按键')
            return True
        if action == 'down':
            if self.pedal_phase_before_press is None:
                self.pedal_phase_before_press = self.mode.phase
            self.pause('踏板按下，等待松开')
            return True
        previous_phase = self.pedal_phase_before_press or self.mode.phase
        self.pedal_phase_before_press = None
        if action.startswith('fault:'):
            self.pause(action)
            raise RuntimeError(action)
        if self.plot_review is not None:
            if self.plot_review.consume(action):
                return True
            self.plot_review.close()
            self.plot_review = None
        if self.pending_start is not None:
            if action in ('toggle_model', 'model'):
                self.accept_task_input('')
            elif action in ('save_success', 'save_failure', 'quit'):
                self.pending_start = None
                print('已取消本次任务输入；未建立新条目，未启动运动。', flush=True)
            else:
                print('请在终端输入任务指令并按键盘回车；当前保持暂停。', flush=True)
            return True
        if action == 'start_or_fail':
            if (self.writer is not None and self.writer.count == 0
                    and self.startup_retry_target is not None):
                print('上一条启动未完成、尚无采集帧：本次Enter重试启动，不结束为空失败。', flush=True)
                self.change('model')
                self.startup_retry_target = None
                return True
            if self.writer is not None:
                self.finish('pedal', 'failure')
                self.prompt()
                return True
            if getattr(self.model, 'human_only', False):
                print('人工测试未加载模型；中H开始跟随，Enter结束失败，B结束成功。', flush=True)
                return True
            action = 'model'
        elif action == 'toggle_human':
            if previous_phase == 'human':
                if getattr(self.model, 'human_only', False):
                    self.pause('人工测试：H停止跟随；未加载模型，不恢复推理')
                    return True
                action = 'model'
            else:
                action = 'human'
        if action == 'toggle_model':
            if previous_phase == 'model' or getattr(self.model, 'human_only', False):
                self.pause('左踏板单踩暂停')
                return True
            action = 'model'
        if action.startswith('fault:'):
            self.pause(action)
            raise RuntimeError(action)
        elif action == 'quit':
            return False
        elif action in ('save_success', 'save_failure'):
            if self.writer:
                self.finish('pedal', 'success' if action == 'save_success' else 'failure')
            else:
                print('当前没有正在记录的新条目，无需重复保存。' +
                      (f'上一条已保存：{self.last_saved_path}' if self.last_saved_path else
                       '请先开始一条采集。'), flush=True)
            self.prompt()
        elif action == 'pause':
            self.pause('左踏板双踩')
        elif action in ('model', 'human'):
            if not self.writer:
                self.request_start(action)
            else:
                self.change(action)
        else:
            self.pause('未匹配踏板信号，请运行 --pedal-calibrate')
        return True

    def accept_model_reply(self, reply):
        """Merge a fresh RTC result using actual successful dispatch progress."""
        generation = reply['generation']
        if (generation != self.mode.generation or self.mode.phase != 'model'
                or self.waiting != generation):
            return False
        if not reply.get('ok'):
            raise RuntimeError(reply['error'])
        if not reply.get('rtc') or 'raw_actions' not in reply:
            raise ValueError('Expected an RTC reply with normalized raw actions')
        if reply.get('action_index_before') != self.request_index:
            raise ValueError('RTC reply does not match the pending observation')
        elapsed = float(reply.get('round_trip_seconds', 0.))
        if not np.isfinite(elapsed) or elapsed < 0:
            raise ValueError('Invalid RTC inference latency')
        if self.model_motion is not None and self.model_motion.pending is not None:
            # Keep the executing waypoint and its normalized prefix together.
            # Merge only after its final acknowledged sample increments committed.
            self.deferred_model_reply = reply
            return True
        consumed = self.mode.committed - self.request_index
        self.mode.accept(generation, reply['actions'], reply['raw_actions'], self.request_index)
        self.rtc_latency = max(self.rtc_latency, elapsed)
        self.waiting = None
        self.request_index = None
        self.writer.event('rtc_merge', generation=generation, consumed_during_inference=consumed,
                          round_trip_seconds=elapsed, remaining=len(self.mode.actions))
        return True

    def dispatch_pedal(self, action):
        """Command failures pause while retaining the already loaded model."""
        try:
            return self.pedal_action(action)
        except Exception as exc:
            self.pause(str(exc))
            if action.startswith('fault:'):
                raise  # A lost pedal must still terminate control.
            if self.writer is not None and self.writer.count == 0 and self.startup_retry_target is not None:
                print('启动尚未完成，保持暂停、保留模型和本条记录；'
                      '处理控制器问题后单踩Enter重试启动，不会保存为空失败。', flush=True)
                return True
            print('操作未完成，保持暂停，模型保留。请先检查控制器状态和连接；'
                  '不会自动重试运动命令。', flush=True)
            return True

    def tick(self):
        if not self.writer or self.mode.phase == "paused":
            return
        if self.pedal is not None and self.pedal.error:
            raise RuntimeError('踏板连接异常，保持暂停等待恢复')
        if self.writer.error:
            raise RuntimeError(f"写盘失败：{self.writer.error}")
        if self.writer.pending.full():
            raise RuntimeError("写盘队列已满，已暂停，未静默丢帧")
        now = time.monotonic()
        if now >= self.next_owner_check:
            self.sensor.check_owners()
            self.next_owner_check = now + 1.
        snapshot = self.sensor.snapshot(self.cfg["freshness_seconds"])
        if self.mode.phase == 'human' and self.cfg['human_control'].get('mode') == 'original':
            runner = self.robot.original_teleop
            if runner is None or runner.error:
                raise RuntimeError('原遥操人工线程异常：' + str(None if runner is None else runner.error))
            return
        query_started = time.monotonic()
        measured_q, measured = self.robot.query()
        query_seconds = time.monotonic() - query_started
        self.model_query_seconds = query_seconds
        interpolated = self.mode.phase == 'model' and self.model_motion is not None
        # Match training: sent-joint FK and hardware gripper encoder.
        sent_q = getattr(self.robot, 'last_sent_q', None)
        sent_pose = (measured if sent_q is None else
                     self.robot.kinematics.fkine(sent_q, unit='degrees'))
        state = state_vector(self.anchor, sent_pose, snapshot["gripper"]["angle"])
        if self.mode.phase == "model":
            if (len(self.mode.actions) <= self.cfg['rtc']['queue_threshold']
                    and self.waiting != self.mode.generation):
                context = {'action_index_before': self.mode.committed,
                           'previous_raw': [a.tolist() for a in self.mode.raw_actions] or None,
                           'inference_delay': math.ceil(self.rtc_latency /
                                                       self.model_action_seconds) if interpolated
                           else math.ceil(self.rtc_latency * self.cfg['fps'])}
                self.model.requests.put_nowait((snapshot, state, self.task, self.mode.generation, context))
                self.request_index = self.mode.committed
                self.waiting = self.mode.generation
            if not self.mode.actions:
                return  # Hold while inference runs; no old action is replayed.
            if interpolated:
                self.tick_model_motion(snapshot, measured_q, measured, state, now, query_seconds)
                return
            action = self.mode.actions[0]
            target = self.command_pose @ pose_matrix(action[:7])
            desired_gripper = action[7]
        else:
            relative = np.linalg.inv(self.hand_anchor) @ snapshot["hand_pose"]
            if (self.cfg['human_control'].get('mode') != 'teleop'
                    and np.linalg.norm(relative[:3, 3]) > self.cfg["max_anchor_distance_m"]):
                raise RuntimeError("采集器偏离接管起点过远，请暂停后重新接管")
            target = self.human_robot_anchor @ relative
            desired_gripper = snapshot["hand"]["angle"]
        desired_target = target.copy()
        height_clipped = False
        if self.mode.phase == 'model':
            target, height_clipped = self.height_guard.apply(measured, target, now)
            if height_clipped and not self.height_clip_active:
                self.writer.event('height_clip', measured_z=float(measured[2, 3]),
                                  desired_z=float(desired_target[2, 3]), accepted_z=float(target[2, 3]))
                print('模型目标轻微越过高度边界：已裁剪；连续越界0.5秒或单次超过5mm会暂停。', flush=True)
            self.height_clip_active = height_clipped
        if self.mode.phase == 'human' and self.cfg['human_control'].get('mode') == 'teleop':
            limited = target.copy()
        else:
            limited = limit_target(measured, target, self.cfg)
        reference = self.record_reference_pose.copy()
        # Actual elapsed control time is stored; the slew never jumps after a pause.
        cycle_dt = now - self.last_control
        if (self.mode.phase == 'human'
                and cycle_dt > self.cfg['human_control']['max_control_gap_seconds']):
            raise RuntimeError(f'人工控制周期超时 {cycle_dt:.4f}s，已暂停，不补发旧目标')
        control_hz = self.cfg['human_control']['hz'] if self.mode.phase == 'human' else self.cfg['fps']
        dt = min(max(cycle_dt, .001), 1. / control_hz)
        grip = self.filter.step(desired_gripper, dt)
        send_started = time.monotonic()
        if self.mode.phase == 'human':
            # Workspace validation above remains strict. The continuous planner
            # tracks the newest mapped target, not a measured-pose 5mm staircase.
            command_q, limited = self.robot.send_human(target, measured_q, dt)
        else:
            command_q, limited = self.robot.send(limited, measured_q)
        send_seconds = time.monotonic() - send_started
        record_due = self.mode.phase != 'human' or now + 1e-9 >= self.next_frame_time
        if record_due:
            self.sensor.publish_gripper(grip)
        if self.mode.phase == 'model':
            self.mode.consume()
        self.command_pose = limited
        self.last_control = now
        if not record_due:
            return
        if self.mode.phase == 'human':
            if not self.next_frame_time:
                self.next_frame_time = now
            while self.next_frame_time <= now + 1e-9:
                self.next_frame_time += 1. / self.cfg['fps']
        row = {
            "timestamp": time.time(), "observation_state": state.tolist(),
            "eef_pose": np.r_[pose_vector(measured), snapshot["gripper"]["angle"]].tolist(),
            "joint_degrees": measured_q.tolist(), "command_joint_degrees": command_q.tolist(),
            "action": delta_action(reference, limited, grip).tolist(),
            "command_reference_pose": pose_vector(reference).tolist(), "command_target_pose": pose_vector(limited).tolist(),
            "desired_target_pose": pose_vector(desired_target).tolist(), "height_clipped": height_clipped,
            "robot_query_seconds": query_seconds, "ik_and_send_seconds": send_seconds,
            "control_tick_dt": cycle_dt, "control_hz_requested": control_hz,
            "intervention": self.mode.phase == "human", "generation": self.mode.generation,
            "hand_angle": snapshot["hand"]["angle"], "hand_error": snapshot["hand"]["error"],
            "control_dt": now - getattr(self, "last_frame_time", now), "sensor_timestamps": snapshot["sensor_timestamps"],
        }
        controller = getattr(self.robot, 'human_controller', None)
        if self.mode.phase == 'human' and controller is not None:
            row['human_control_metrics'] = controller.metrics.copy()
        self.last_frame_time = now
        self.writer.append(row, snapshot["images"])
        self.record_reference_pose = limited.copy()

    def tick_model_motion(self, snapshot, measured_q, measured, state, now, query_seconds):
        motion = self.model_motion
        if motion.pending is None:
            try:
                motion.prepare(self.mode.actions[0], measured, self.height_guard, now,
                               cancelled=lambda: not self.keys.empty())
            except InterruptedError:
                if not self.keys.empty():
                    return  # Let the main loop dispatch the pedal; no sample sent.
                raise
            self.model_action_started = now
            if motion.pending['clipped'] and not self.height_clip_active:
                self.writer.event('height_clip', measured_z=float(measured[2, 3]),
                    desired_z=float(motion.pending['desired'][2, 3]),
                    accepted_z=float(motion.pending['target'][2, 3]))
            self.height_clip_active = motion.pending['clipped']
            if motion.pending.get('height_hold'):
                self.writer.event('height_boundary_hold',
                    desired_z=float(motion.pending['desired'][2, 3]),
                    held_z=float(motion.pending['target'][2, 3]),
                    reason='Unsafe interpolation rejected; inference continues at last safe waypoint')
        if not motion.due(time.monotonic()):
            return
        budget = motion.pending['execution_budget_seconds']
        if budget is not None and time.monotonic() - self.model_action_started > budget:
            raise RuntimeError(f'模型执行卡顿超时：超过本动作预算{budget:.3f}s，已暂停')
        # Progress watchdog: a healthy but slower sequence is different from
        # one long scheduling stall. Both this gap and the absolute goal limit
        # are checked before another SDK motion command can be sent.
        max_gap = self.cfg['model_execution'].get('max_servo_gap_seconds')
        previous_progress = motion.last_sample if motion.pending['index'] else self.model_action_started
        gap = time.monotonic() - previous_progress
        if max_gap is not None and gap > max_gap:
            raise RuntimeError(f'模型伺服发送中断{gap:.3f}s，超过{max_gap:.3f}s；未发送新目标，已暂停')
        # IK retries may be slow: honor a pedal event and recheck inputs before
        # sending anything. In-flight interpolation is discarded by pause().
        if not self.keys.empty():
            return
        self.sensor.snapshot(self.cfg['freshness_seconds'])
        if time.monotonic() - now > .1:
            measured_q, measured = self.robot.query()
            snapshot = self.sensor.snapshot(self.cfg['freshness_seconds'])
            sent_q = getattr(self.robot, 'last_sent_q', None)
            sent_pose = measured if sent_q is None else self.robot.kinematics.fkine(sent_q, unit='degrees')
            state = state_vector(self.anchor, sent_pose, snapshot['gripper']['angle'])
            self.sensor.check_owners()
        packet = motion.pending
        q = motion.sample()
        send_started = time.monotonic()
        self.robot.send_model_sample(q, measured_q)
        sample_time = time.monotonic()
        complete = motion.acknowledge(sample_time)
        if complete:
            self.sensor.publish_gripper(packet['gripper'])
            self.model_gripper = packet['gripper']
            # RTC can replace its leftover prefix during interpolation. The
            # active first action is pinned by accept_model_reply below.
            self.mode.consume()
            self.command_pose = motion.pose.copy()
            self.model_action_seconds = max(motion.period,
                sample_time - self.model_action_started + motion.period)
            if self.deferred_model_reply is not None:
                reply, self.deferred_model_reply = self.deferred_model_reply, None
                self.accept_model_reply(reply)
        if now + 1e-9 < self.next_frame_time:
            return
        pose = self.robot.kinematics.fkine(q, unit='degrees')
        self.writer.append({
            'timestamp': time.time(), 'observation_state': state.tolist(),
            'eef_pose': np.r_[pose_vector(measured), snapshot['gripper']['angle']].tolist(),
            'joint_degrees': measured_q.tolist(), 'command_joint_degrees': q.tolist(),
            'action': delta_action(self.record_reference_pose, pose, self.model_gripper).tolist(),
            'command_reference_pose': pose_vector(self.record_reference_pose).tolist(),
            'command_target_pose': pose_vector(pose).tolist(),
            'desired_target_pose': pose_vector(packet['desired']).tolist(),
            'waypoint_target_pose': pose_vector(packet['target']).tolist(),
            'height_clipped': packet['clipped'], 'intervention': False,
            'height_boundary_hold': packet.get('height_hold', False),
            'generation': self.mode.generation, 'human_backend': None,
            'model_backend': 'cumulative_interpolated', 'waypoint_complete': complete,
            'interpolation_index': packet['index'], 'interpolation_steps': packet['steps'],
            'model_actions_completed': self.mode.committed,
            'model_action_seconds': self.model_action_seconds,
            'model_planned_seconds': packet['planned_seconds'],
            'model_expected_seconds': packet['expected_seconds'],
            'model_watchdog_seconds': packet['execution_budget_seconds'],
            'hand_angle': snapshot['hand']['angle'], 'hand_error': snapshot['hand']['error'],
            'sensor_timestamps': snapshot['sensor_timestamps'],
            'robot_query_seconds': query_seconds, 'ik_and_send_seconds': sample_time - send_started,
            'control_tick_dt': now - self.last_control,
            'control_dt': now - self.last_frame_time, 'control_hz_requested': 1. / motion.period,
        }, snapshot['images'])
        self.record_reference_pose = pose.copy()
        self.last_frame_time = now
        self.last_control = now
        self.next_frame_time = now + 1. / self.cfg['fps']

    def control_period(self):
        if self.mode.phase == 'model' and self.model_motion is not None:
            return self.model_motion.period
        hz = self.cfg['human_control']['hz'] if self.mode.phase == 'human' else self.cfg['fps']
        return 1. / hz

    def loop_delay(self, started):
        motion = self.model_motion
        if (self.mode.phase == 'model' and motion is not None and
                motion.last_sample is not None and self.mode.actions):
            # Wake early enough to query the arm before the next actual send
            # deadline. If due() rejected an early tick, do not wait a second
            # full 10ms cycle. due() still forbids sends less than 10ms apart.
            return max(0., motion.last_sample + motion.period - time.monotonic()
                       - self.model_query_seconds)
        return max(0., self.control_period() - (time.monotonic() - started))

    def run(self):
        self.prompt()
        stage = "ready"
        if (self.cfg.get('input_device') != 'pedal' or
                (self.cfg.get('task_prompt', {}).get('enabled', False)
                 and self.cfg['task_prompt'].get('scope', 'episode') != 'session')):
            threading.Thread(target=self.keyboard, daemon=True).start()
        try:
            while rclpy.ok():
                started = time.monotonic()
                # Input is checked before every servo step, including while a model request is running.
                while not self.keys.empty():
                    key = self.keys.get_nowait()
                    if key.startswith('@idle_task:'):
                        if (self.rollout_controls() and self.writer is None
                                and self.cfg.get('task_prompt', {}).get('scope') != 'session'):
                            selected = key[len('@idle_task:'):].strip()
                            if selected:
                                self.task = selected
                                print(f'下一条任务已设置：{self.task}。左Enter单踩开始。', flush=True)
                        else:
                            print('采集中不更改本条任务；结束后再设置下一条。', flush=True)
                        continue
                    if key.startswith('@pedal:'):
                        if not self.dispatch_pedal(key[len('@pedal:'):]):
                            return
                        continue
                    if key.startswith('@task:'):
                        try:
                            self.accept_task_input(key[len('@task:'):])
                            stage = 'episode' if self.writer else 'ready'
                        except Exception as exc:
                            self.pause(str(exc))
                        continue
                    if key.lower() == "q":
                        return
                    try:
                        if stage == "ready" and key == "":
                            self.request_start('keyboard')
                            stage = 'episode' if self.writer else 'ready'
                        elif stage == "episode":
                            if key.lower() in ("", "s", "f"):
                                outcome = {"s": "success", "f": "failure"}.get(key.lower(), "unreviewed")
                                self.finish("operator", outcome)
                                stage = "ready"
                                self.prompt()
                            elif key.lower() in ("p", "m", "h"):
                                if key.lower() == "p":
                                    self.pause()
                                else:
                                    self.change("model" if key.lower() == "m" else "human")
                    except Exception as exc:
                        self.pause(str(exc))
                while not self.model.replies.empty():
                    reply = self.model.replies.get_nowait()
                    try:
                        self.accept_model_reply(reply)
                    except Exception as exc:
                        self.pause(str(exc))
                try:
                    self.tick()
                except Exception as exc:
                    self.pause(str(exc))
                time.sleep(self.loop_delay(started))
        finally:
            self.finish("shutdown")


def configure_session_task(cfg):
    prompt = cfg.get('task_prompt', {})
    if not prompt.get('enabled', False) or prompt.get('scope', 'episode') != 'session':
        return
    default = cfg['default_task']
    selected = input(f'请输入本次DAgger采集的任务指令（只输入一次，直接Enter沿用：{default}）：').strip()
    cfg['default_task'] = selected or default
    print(f'本次任务已设置：{cfg["default_task"]}。后续所有条目默认使用同一任务。', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=HERE / "config.json")
    parser.add_argument("--check", action="store_true", help="Read-only sensors, control owners and robot pose")
    parser.add_argument("--shadow", action="store_true", help="Read-only real camera/model inference; never enables motion")
    parser.add_argument("--id", help="Data collection serial number; pedal mode defaults to 0")
    parser.add_argument('--pedal-test', action='store_true', help='只测试踏板，不连接机械臂或模型')
    parser.add_argument('--pedal-calibrate', action='store_true', help='按配置学习踏板信号；两键模式只学左、中，不改写脚踏硬件')
    parser.add_argument('--keyboard', action='store_true', help='显式使用旧键盘模式')
    parser.add_argument('--sensor-test', action='store_true', help='只监听传感器15秒，不连接机械臂、不加载模型')
    parser.add_argument('--human-only', action='store_true', help='只测试人工跟随，不加载模型；中单踩使能后会控制机械臂')
    args = parser.parse_args()
    if args.human_only and args.shadow:
        parser.error('--human-only and --shadow cannot be combined')
    cfg = json.loads(args.config.read_text())
    if args.pedal_test or args.pedal_calibrate:
        pedal_test(args.config.resolve(), args.pedal_calibrate)
        return
    if args.keyboard:
        cfg['input_device'] = 'keyboard'
    if not (args.sensor_test or args.check or args.shadow):
        configure_session_task(cfg)
    if cfg.get('input_device') == 'pedal' and not (args.sensor_test or args.check or args.shadow):
        pedal = cfg['pedal']
        layout(pedal['bindings'], pedal.get('mode', 'three'))
    check_image_conversion()
    lock = open("/tmp/umi-dagger-controller.lock", "w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    rclpy.init()
    sensor = Sensors()
    sensor.sync_config = cfg.get("sensor_sync", {})
    def spin_ros():
        from rclpy.executors import ExternalShutdownException
        try:
            rclpy.spin(sensor)
        except ExternalShutdownException:
            pass
    spin = threading.Thread(target=spin_ros, daemon=True)
    spin.start()
    robot = model = pedal = None
    try:
        if args.sensor_test:
            print('只读监听传感器15秒：不连接机械臂、不加载模型、不读取脚踏。', flush=True)
            started = time.monotonic()
            while time.monotonic() - started < 15. and rclpy.ok():
                time.sleep(.1)
            now = time.monotonic()
            with sensor.lock:
                for key in [*CAMERAS, 'pose', 'hand', 'gripper']:
                    stats = sensor.receive_stats.get(key)
                    if not stats:
                        print(f'{key}: never_received', flush=True)
                        continue
                    span = stats['last'] - stats['first']
                    hz = (stats['count'] - 1) / span if span > 0 else 0.
                    gap = max(stats['max_gap'], now - stats['last'])
                    print(f'{key}: received={stats["count"]}, rate={hz:.1f}Hz, '
                          f'max_receive_gap={gap:.3f}s, last_age={now - stats["last"]:.3f}s', flush=True)
            return
        snapshot = wait_sensors(sensor, cfg)
        robot = Robot(cfg)
        q, anchor = robot.query()
        servo_state, controller_mode = robot.controller_status()
        print("检查通过：两路图像、采集器定位、两只夹爪有新数据；无重复控制通道。")
        print(f"机械臂查询成功，末端位置（米）：{np.round(anchor[:3, 3], 4).tolist()}。未使能运动。", flush=True)
        print(f'当前伺服状态={servo_state}（0停止/1就绪/2报警/3运行），'
              f'控制器模式={controller_mode}（0示教/1远程/2运行）。只读查询。', flush=True)
        if args.check:
            if cfg.get('input_device') == 'pedal':
                pedal = PedalInput(args.config.resolve(), queue.Queue())
                pedal.wait_ready()
            return
        if not sys.stdin.isatty() and not args.shadow and cfg.get('input_device') != 'pedal':
            raise RuntimeError("采集需要交互式终端，不能在没有键盘输入的后台启动")
        if args.shadow:
            operator_id = 'shadow'
        elif args.id:
            operator_id = args.id
        elif cfg.get('input_device') == 'pedal':
            operator_id = 'human-test' if args.human_only else '0'
        else:
            operator_id = input('请输入记录数据的 id 序列号 [0]：').strip() or '0'
        if not re.fullmatch(r"[\w-]+", operator_id):
            raise ValueError("序号只允许字母、数字、下划线和连字符")
        session = Path(cfg["dataset_root"]) / (operator_id + "-" + datetime.now().strftime("%y-%m-%d"))
        session.mkdir(parents=True, exist_ok=True)
        if args.human_only:
            model = HumanOnlyModel()
            print('人工跟随测试：未加载模型。H开始跟随/停止跟随，Enter失败保存，B成功保存。Ctrl+C保存未审核记录。', flush=True)
        else:
            model = ModelProcess(args.config.resolve(), cfg, session)
            model.wait_ready()
            print('模型加载完成，重新等待传感器稳定；仍未使能运动。', flush=True)
        snapshot = wait_sensors(sensor, cfg)
        if args.shadow:
            print(json.dumps(shadow_rtc(model, sensor, robot, cfg), ensure_ascii=False), flush=True)
            return
        collection = Session(cfg, sensor, robot, model, session, operator_id)
        if cfg.get('input_device') == 'pedal':
            pedal = PedalInput(args.config.resolve(), collection.keys)
            pedal.wait_ready()
            collection.pedal = pedal
        collection.run()
    finally:
        try:
            if robot:
                robot.close()
        finally:
            try:
                if pedal:
                    pedal.close()
            finally:
                try:
                    if model:
                        model.close()
                finally:
                    if rclpy.ok():
                        rclpy.shutdown()
                    spin.join(timeout=2)
                    sensor.destroy_node()
                    lock.close()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("已停止。")
    except Exception as exc:
        print(f"启动/运行失败：{exc}", file=sys.stderr)
        sys.exit(1)
