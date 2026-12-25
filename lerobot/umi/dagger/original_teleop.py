"""Run the actual legacy IK worker behind a cancellable motion lease.

No original node construction or initialization is invoked. The legacy worker's
code object is reused with private globals for a guarded SDK and stop predicate;
the imported module and its globals remain untouched. Observation queries and
recording run on a separate thread, after successful commands, not before them.
"""
import queue
import threading
import time
import types
from types import SimpleNamespace

import numpy as np

from core import delta_action, pose_vector
from teleop_ik import BudgetedIK


class PoseQueue(queue.Queue):
    def __init__(self, owner):
        super().__init__(maxsize=3)  # Same depth as the working legacy teleop.
        self.owner = owner

    def get(self, *args, **kwargs):
        item = super().get(*args, **kwargs)
        if item is None:
            raise queue.Empty
        # The IK worker may spend time on an unreachable target. Resume with
        # the newest hand pose, never replay the intervening queued targets.
        while True:
            try:
                newer = queue.Queue.get(self, block=False)
            except queue.Empty:
                break
            if newer is None:
                raise queue.Empty
            item = newer
            self.owner.queue_replaced += 1
        self.owner.context.active_packet = item
        if self.owner.budgeted_ik is not None:
            self.owner.budgeted_ik.begin(item)
        return item['enqueue_time'], item['target'].copy()

    def offer(self, packet):
        try:
            self.put_nowait(packet)
        except queue.Full:
            try:
                queue.Queue.get(self, block=False)
                self.owner.queue_replaced += 1
            except queue.Empty:
                pass
            self.put_nowait(packet)


class SupersededTarget(RuntimeError):
    """Unsent stale target: keep manual mode and wait for a newer pose."""


class OriginalTeleop:
    def __init__(self, robot, sensor, writer, cfg, generation, task_anchor,
                 robot_anchor, hand_anchor, measured_q, legacy, kinematics):
        self.robot, self.sensor, self.writer, self.cfg = robot, sensor, writer, cfg
        self.generation = generation
        self.task_anchor = task_anchor.copy()
        self.robot_anchor = robot_anchor.copy()
        self.hand_inverse = np.linalg.inv(hand_anchor)
        self.motion_lock = threading.Lock()
        self.stopped = threading.Event()
        self.cancelled = threading.Event()
        self.observer_stopped = threading.Event()
        self.error = None
        self.samples = queue.Queue(maxsize=30)
        self.reference = robot_anchor.copy()
        self.previous_stamp = None
        self.last_dispatch = None
        self.last_measured = np.asarray(measured_q).copy()
        self.command_count = 0
        self.queue_replaced = 0
        self.stale_skips = 0
        self.skipping_stale = False
        self.initial_q = np.asarray(measured_q).copy()
        self.budgeted_ik = (BudgetedIK(kinematics, self.stopped, cfg['human_control'])
                            if cfg.get('human_control', {}).get('bounded_ik', False) else None)
        self.context = SimpleNamespace(
            socket_fd=robot.servo, ik_solver=self.budgeted_ik or kinematics,
            q_current_deg=np.asarray(measured_q).copy(),
            q_current_rad=np.radians(measured_q),
            JOINT_LIMITS=np.degrees(np.column_stack((kinematics.joint_limits['lower'],
                                                    kinematics.joint_limits['upper']))),
            MAX_DELTA_DEG=40., active_packet=None)
        self.context._ik_valid = types.MethodType(legacy.ArmTeleopNode._ik_valid, self.context)
        self.context._get_current_q_deg = self.recover_seed
        # Legacy logs are diagnostics only and must not block command delivery.
        logger = SimpleNamespace(info=lambda *a, **k: None, warn=lambda *a, **k: None,
                                 error=self.legacy_error)
        self.context.get_logger = lambda: logger
        self.pose_queue = PoseQueue(self)
        self.context.pose_queue = self.pose_queue
        original = legacy.ArmTeleopNode._ik_worker
        worker_globals = dict(original.__globals__)
        worker_globals['rclpy'] = SimpleNamespace(ok=lambda: not self.stopped.is_set())
        worker_globals['nrc'] = SimpleNamespace(set_servoJ_pos=self.dispatch)
        self.worker_function = types.FunctionType(original.__code__, worker_globals,
                                                  original.__name__, original.__defaults__, original.__closure__)
        self.threads = [threading.Thread(target=self.produce, daemon=True),
                        threading.Thread(target=self.work, daemon=True),
                        threading.Thread(target=self.observe, daemon=True)]

    def fail(self, error):
        if self.error is None:
            self.error = str(error)
        self.stopped.set()

    def legacy_error(self, message, **kwargs):
        if not self.cancelled.is_set() and not self.skipping_stale:
            self.fail(RuntimeError(message))

    def recover_seed(self):
        if self.skipping_stale:
            self.skipping_stale = False
            # The discarded solution was not sent. Never advance its IK seed.
            previous = self.robot.last_sent_q
            return (self.initial_q if previous is None else previous).tolist()
        return self.last_measured.tolist()

    def start(self):
        for thread in self.threads:
            thread.start()

    def work(self):
        try:
            self.worker_function(self.context)
        except Exception as exc:
            self.fail(exc)

    def produce(self):
        period = 1. / self.cfg['fps']
        deadline = time.monotonic()
        try:
            while not self.stopped.is_set():
                if self.writer.error or self.writer.pending.full():
                    raise RuntimeError('人工记录写盘失败或队列已满，停止运动')
                snapshot = self.sensor.snapshot(self.cfg['freshness_seconds'])
                target = self.robot_anchor @ self.hand_inverse @ snapshot['hand_pose']
                packet = {'enqueue_time': time.time(), 'enqueue_monotonic': time.monotonic(), 'target': target,
                          'snapshot': snapshot}
                with self.motion_lock:
                    if self.stopped.is_set():
                        return
                    self.sensor.publish_gripper(snapshot['hand']['angle'])
                    self.pose_queue.offer(packet)
                deadline += period
                # Never burst old samples to catch up after a scheduling delay.
                deadline = max(deadline, time.monotonic())
                self.stopped.wait(max(0., deadline - time.monotonic()))
        except Exception as exc:
            self.fail(exc)

    def dispatch(self, fd, q):
        # Only this critical section may call the motion SDK. stop_motion takes
        # the same lock before closing servoJ or allowing a model handover.
        with self.motion_lock:
            if self.stopped.is_set() or not self.robot.servo_open:
                raise RuntimeError('原遥操控制权已撤销，禁止旧指令发送')
            if self.samples.full():
                self.fail(RuntimeError('人工观测队列已满，停止运动'))
                raise RuntimeError(self.error)
            # Sensor validity is checked again after potentially slow IK retries.
            self.sensor.snapshot(self.cfg['freshness_seconds'])
            sync = self.cfg.get('sensor_sync', {})
            target_age_limit = min(self.cfg['freshness_seconds'], sync.get('max_age_seconds', .5))
            if time.monotonic() - self.context.active_packet['enqueue_monotonic'] > target_age_limit:
                self.skipping_stale = True
                self.stale_skips += 1
                raise SupersededTarget('旧目标已丢弃，继续接收最新人工目标')
            self.robot.checked(self.robot.sdk.set_servoJ_pos, fd, q)
            now = time.monotonic()
            packet = {**self.context.active_packet, 'command_q': np.asarray(q).copy(),
                      'dispatch_time': time.time(), 'dispatch_monotonic': now,
                      'dispatch_dt': 0. if self.last_dispatch is None else now - self.last_dispatch}
            packet['ik_diagnostics'] = dict(packet.get('ik_diagnostics', {}))
            self.last_dispatch = now
            self.robot.last_sent_q = packet['command_q'].copy()
            self.samples.put_nowait(packet)
            self.command_count += 1
            return self.robot.sdk.SUCCESS

    def observe(self):
        try:
            while not self.observer_stopped.is_set() or not self.samples.empty():
                try:
                    packet = self.samples.get(timeout=.05)
                except queue.Empty:
                    continue
                snapshot = packet['snapshot']
                query_started = time.monotonic()
                q, measured = self.robot.query()
                measured_time = time.time()
                self.last_measured = q.copy()
                pose = self.robot.kinematics.fkine(packet['command_q'], unit='degrees')
                angle = snapshot['gripper']['angle']
                grip = snapshot['hand']['angle']
                row = {
                    'timestamp': packet['dispatch_time'],
                    'observation_state': np.r_[pose_vector(np.linalg.inv(self.task_anchor) @ measured), angle].tolist(),
                    'eef_pose': np.r_[pose_vector(measured), angle].tolist(),
                    'joint_degrees': q.tolist(), 'command_joint_degrees': packet['command_q'].tolist(),
                    'action': delta_action(self.reference, pose, grip).tolist(),
                    'command_reference_pose': pose_vector(self.reference).tolist(),
                    'command_target_pose': pose_vector(pose).tolist(),
                    'desired_target_pose': pose_vector(packet['target']).tolist(),
                    'intervention': True, 'generation': self.generation,
                    'hand_angle': grip, 'hand_error': snapshot['hand']['error'],
                    'control_dt': 0. if self.previous_stamp is None else packet['dispatch_time'] - self.previous_stamp,
                    'control_tick_dt': packet['dispatch_dt'], 'control_hz_requested': self.cfg['fps'],
                    'sensor_timestamps': snapshot['sensor_timestamps'],
                    'robot_query_seconds': time.monotonic() - query_started,
                    'measurement_timestamp': measured_time,
                    'measurement_after_command_seconds': measured_time - packet['dispatch_time'],
                    'target_queue_seconds': packet['dispatch_time'] - packet['enqueue_time'],
                    'human_backend': 'original_ik_worker',
                    'superseded_targets_skipped': self.stale_skips,
                    'queued_targets_replaced': self.queue_replaced,
                    'ik_diagnostics': packet.get('ik_diagnostics', {}),
                }
                self.writer.append(row, snapshot['images'])
                self.reference = pose.copy()
                self.previous_stamp = packet['dispatch_time']
        except Exception as exc:
            self.fail(exc)

    def stop_motion(self):
        with self.motion_lock:
            self.cancelled.set()
            self.stopped.set()
            while True:
                try:
                    # Bypass PoseQueue.get's legacy adaptation during draining.
                    queue.Queue.get(self.pose_queue, block=False)
                except queue.Empty:
                    break
            self.pose_queue.put_nowait(None)

    def join(self):
        # Drain successful command records before the episode writer is closed.
        for thread in self.threads[:2]:
            if thread.ident is not None:
                thread.join(timeout=2.)
        self.observer_stopped.set()
        if self.threads[2].ident is not None:
            self.threads[2].join(timeout=2.)
        if any(thread.is_alive() for thread in self.threads):
            raise RuntimeError('原遥操线程未退出，禁止切换控制权或关闭记录')
