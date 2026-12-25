"""Read-only ROS inputs and the single robot command owner."""
import ctypes
from collections import deque
import sys
import threading
import time
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
import rclpy
from cv_bridge import CvBridge
from data_msgs.msg import Gripper
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, qos_profile_sensor_data
from sensor_msgs.msg import Image

from core import CAMERAS, pose_matrix
from human_control import HumanController
from observation import synchronized_values


def check_image_conversion():
    """Fail before ROS startup if cv_bridge's native dependencies cannot load."""
    message = Image()
    message.height, message.width, message.step = 2, 2, 6
    message.encoding = 'bgr8'
    message.data = bytes([1, 2, 3] * 4)
    converted = CvBridge().imgmsg_to_cv2(message, 'rgb8')
    if converted.shape != (2, 2, 3) or not np.array_equal(converted[0, 0], [3, 2, 1]):
        raise RuntimeError('图像转换启动自检失败，未连接机械臂')


def sensor_age_issues(values, required, max_age, now, ros_now):
    """Distinguish stopped callbacks from old camera source timestamps."""
    topics = {**CAMERAS, 'pose': '/pika_pose', 'hand': '/sensor/gripper/data',
              'gripper': '/gripper/gripper/data'}
    issues = []
    for key in required:
        topic = topics.get(key, key)
        if key not in values:
            issues.append(f'{key} (topic={topic}, never_received)')
            continue
        receive_age = now - values[key][0]
        stamp_age = ros_now - values[key][1]
        if receive_age > max_age or not -.2 <= stamp_age <= max_age:
            issues.append(f'{key} (topic={topic}, receive_age={receive_age:.3f}s, '
                          f'stamp_age={stamp_age:.3f}s, limit={max_age:.3f}s)')
    return issues


class Sensors(Node):
    def __init__(self):
        super().__init__("umi_dagger")
        self.lock = threading.Lock()
        self.values = {}
        self.histories = {}
        self.sync_config = {}
        self.receive_stats = {}
        self.bridge = CvBridge()
        self.subscriptions_owned = []
        # Control needs the latest image, not a backlog after a scheduling stall.
        image_qos = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=1,
                               reliability=ReliabilityPolicy.BEST_EFFORT)
        for key, topic in CAMERAS.items():
            self.subscriptions_owned.append(self.create_subscription(
                Image, topic, lambda m, k=key: self.image(k, m), image_qos))
        self.subscriptions_owned.extend([
            self.create_subscription(PoseStamped, "/pika_pose", self.pose, qos_profile_sensor_data),
            self.create_subscription(Gripper, "/sensor/gripper/data", lambda m: self.gripper("hand", m), qos_profile_sensor_data),
            self.create_subscription(Gripper, "/gripper/gripper/data", lambda m: self.gripper("gripper", m), qos_profile_sensor_data),
        ])
        # Deliberately create no command publishers until preflight succeeds.
        self.command_pub = None

    def store(self, key, msg, value):
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        with self.lock:
            now = time.monotonic()
            stats = self.receive_stats.setdefault(key, {'count': 0, 'first': now, 'last': now, 'max_gap': 0.})
            stats['max_gap'] = max(stats['max_gap'], now - stats['last'])
            stats['count'] += 1
            stats['last'] = now
            self.values[key] = (now, stamp, value)
            # 12 gripper samples at 167Hz cover only ~72ms, shorter than the
            # allowed 100ms camera age. Keep enough telemetry for delayed frames
            # without retaining hundreds of full-resolution camera images.
            self.histories.setdefault(key, deque(maxlen=16 if key in CAMERAS else 128)).append((now, stamp, value))

    def image(self, key, msg):
        try:
            image = self.bridge.imgmsg_to_cv2(msg, "rgb8")
            if image.ndim == 3 and image.shape[2] == 3:
                self.store(key, msg, image)
        except Exception as exc:
            self.get_logger().error(f"Image conversion: {exc}")

    def pose(self, msg):
        p, q = msg.pose.position, msg.pose.orientation
        try:
            self.store("pose", msg, pose_matrix([p.x, p.y, p.z, q.x, q.y, q.z, q.w]))
        except ValueError:
            pass  # No refresh: the input watchdog pauses on invalid tracking.

    def gripper(self, key, msg):
        self.store(key, msg, {"angle": float(msg.angle), "error": bool(msg.error), "distance": float(msg.distance)})

    def snapshot(self, max_age):
        now, ros_now = time.monotonic(), self.get_clock().now().nanoseconds * 1e-9
        with self.lock:
            values = self.values.copy()
            histories = {k: list(v) for k, v in getattr(self, 'histories', {}).items()}
        sync = getattr(self, 'sync_config', {})
        reference = skew = None
        if sync.get('enabled', False):
            # Allow a bounded camera delay while requiring live control feedback.
            # Historical telemetry is still paired to the image timestamp below.
            missing = sensor_age_issues(values, ('pose', 'hand', 'gripper'),
                min(max_age, sync['max_age_seconds']), now, ros_now)
            if missing:
                raise RuntimeError('Missing/stale live control feedback: ' + ', '.join(missing))
            values, reference, skew = synchronized_values(
                histories, list(CAMERAS), now, ros_now,
                min(max_age, sync.get('max_camera_age_seconds', sync['max_age_seconds'])), sync['max_skew_seconds'],
                sync['camera_skew_seconds'])
        required = [*CAMERAS, "pose", "hand", "gripper"]
        missing = sensor_age_issues(values, required, max_age, now, ros_now)
        if missing:
            raise RuntimeError("Missing/stale sensor data: " + ", ".join(missing))
        for key in ("hand", "gripper"):
            angle = values[key][2]["angle"]
            error = values[key][2]["error"]
            if not np.isfinite(angle) or not 0 <= angle <= 1.67:
                raise RuntimeError(f"Invalid {key} angle")
            # Existing driver flags range clipping at exactly 0/1.67 as error.
            # Retain this flag in the dataset; other error reports stop control.
            if error and angle not in (0., 1.67):
                raise RuntimeError(f"{key} reports an error: angle={angle:.6f}rad")
        return {"images": {k: values[k][2] for k in CAMERAS},
                "hand_pose": values["pose"][2], "hand": values["hand"][2],
                "gripper": values["gripper"][2],
                "sensor_timestamps": {k: values[k][1] for k in required},
                "observation_timestamp": reference, "sensor_skew_seconds": skew}

    def check_owners(self):
        if self.count_subscribers("/sensor/gripper/joint_state"):
            raise RuntimeError("Hand-to-hardware direct control is still active. Restart dagger_start.sh.")
        for topic in ("/gripper/gripper/ctrl", "/gripper/gripper/joint_state_ctrl", "/arm_trajectory", "/arm_trajectory_joint", "/hardware/gripper/ctrl", "/hardware/gripper_cmd"):
            owners = [x.node_name for x in self.get_publishers_info_by_topic(topic)
                      if x.node_name != self.get_name()]
            if owners:
                raise RuntimeError(f"Another controller is active on {topic}: {owners}")
        names = set(self.get_node_names()) - {self.get_name()}
        if names & {"arm_teleop_node", "tianchain_arm_control_node", "tianchain_arm_control_node_chunk",
                    "arm_control_node", "infer_bridge_node", "infer_bridge_node_chunk"}:
            raise RuntimeError("An old robot control node is still running")

    def publish_gripper(self, angle):
        if self.command_pub is None:
            self.command_pub = self.create_publisher(Gripper, "/gripper/gripper/ctrl", 1)
        message = Gripper()
        message.header.stamp = self.get_clock().now().to_msg()
        message.enable = True
        message.angle = float(angle)
        message.distance = 0.0  # Explicit native motor angle, no competing distance mapping.
        message.set_zero = False
        self.command_pub.publish(message)


class Robot:
    """Construction and query are read-only. enable() is called only by m/h."""
    def __init__(self, cfg):
        base = Path(__file__).resolve().parents[1] / "22.07/TCB_SDK/example"
        self.base = base
        sys.path.insert(0, str(base))
        sys.path.insert(0, str(base / "天链机器人-机械臂SDK(Python)/Python/Linux/x86/2403_SDK_x86"))
        import nrc_interface
        from tl_kinematics import RobotKinematics
        self.sdk = nrc_interface
        # The SWIG int& output is not exposed as a Python mutable integer.
        # Use the documented C ABI from the SAME library/connection registry.
        self.status_api = ctypes.CDLL(str(Path(nrc_interface.__file__).with_name('_nrc_host.so')))
        for name in ('get_servo_state_c', 'get_current_mode_c'):
            function = getattr(self.status_api, name)
            function.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_int)]
            function.restype = ctypes.c_int
        self.cfg = cfg
        self.kinematics = RobotKinematics(str(base / "../models/TCB710_06N_urdf/urdf/TCB710_06N_urdf.urdf"),
                                          "tl_robot_link0", "tl_robot_link_end", publish_ik_values=False)
        self.ctrl = self.sdk.connect_robot(cfg["robot_ip"], "6001")
        self.servo = None
        self.servo_open = False
        if self.ctrl <= 0:
            raise RuntimeError("Could not connect to robot query port 6001")

    def checked(self, function, *args):
        ret = function(*args)
        if ret is not None and ret != self.sdk.SUCCESS:
            meaning = {-6: 'TIMEOUT', -5: 'EXCEPTION', -4: 'OPERATION_NOT_ALLOWED',
                       -3: 'PARAM_ERR', -2: 'DISCONNECT', -1: 'RECEIVE_FAILED'}
            raise RuntimeError(f"{function.__name__} failed: {ret} ({meaning.get(ret, 'UNKNOWN')})")

    def query(self):
        if self.ctrl is None:
            self.reconnect_query()
        result = self.sdk.VectorDouble(7)
        self.checked(self.sdk.get_current_position, self.ctrl, 0, result)
        q = np.array([result[i] for i in range(7)])
        if not np.isfinite(q).all():
            raise RuntimeError("Invalid measured joints")
        return q, self.kinematics.fkine(q, unit="degrees")

    def _read_status(self, name):
        value = ctypes.c_int(-1)
        self.checked(getattr(self.status_api, name), self.ctrl, ctypes.byref(value))
        return value.value

    def controller_status(self):
        """Read-only state/mode inspection; never clears faults or enables power."""
        return self._read_status('get_servo_state_c'), self._read_status('get_current_mode_c')

    def wait_servo_state(self, expected, timeout=3.):
        start = time.monotonic()
        while True:
            state = self._read_status('get_servo_state_c')
            if state == expected:
                return
            if state == 2:
                raise RuntimeError('机械臂处于报警状态(2)，请在控制器上检查并处理；程序不会自动清错')
            if time.monotonic() - start >= timeout:
                raise RuntimeError(f'等待伺服状态 {expected} 超时，当前状态 {state}；未打开 servoJ')
            time.sleep(.05)

    def wait_controller_mode(self, expected, timeout=3.):
        start = time.monotonic()
        while True:
            state, mode = self.controller_status()
            if state == 2:
                raise RuntimeError('切换模式期间机械臂报警；未请求上电')
            if mode == expected:
                return
            if time.monotonic() - start >= timeout:
                raise RuntimeError(f'等待控制器模式 {expected} 超时，当前模式 {mode}；未请求上电')
            time.sleep(.05)

    def power_on_once(self, timeout=3.):
        """Resolve an ambiguous power-on reply by readback, never by resending."""
        result = self.sdk.set_servo_poweron(self.ctrl)
        if result in (None, self.sdk.SUCCESS):
            self.wait_servo_state(3)
            self.wait_controller_mode(2)
            return
        if result not in (-1, -6):
            def set_servo_poweron():
                return result
            self.checked(set_servo_poweron)  # A rejection is never overridden by readback.
        print(f'上电返回{result}，只读确认实际状态；不重复发送上电命令。', flush=True)
        started = time.monotonic()
        consecutive = 0
        while True:
            state, mode = self.controller_status()
            if state == 2:
                raise RuntimeError('上电确认期间机械臂报警，未打开servoJ')
            if mode != 2 or state not in (0, 1, 3):
                raise RuntimeError(f'上电状态未确认：伺服={state}，模式={mode}；未打开servoJ')
            consecutive = consecutive + 1 if state == 3 else 0
            if consecutive >= 2:
                print('两次独立查询确认伺服=3、模式=2，上电已完成；继续本次启动。', flush=True)
                return
            if time.monotonic() - started >= timeout:
                raise RuntimeError(f'set_servo_poweron failed: {result}; readback not confirmed '
                                   f'(伺服={state}，模式={mode})；未打开servoJ')
            time.sleep(.05)

    def enable(self, control_mode='model'):
        if self.servo_open:
            return
        defaults = {'speed_percent': 20, 'vmax': 30., 'amax': 300., 'jmax': 5000.}
        if control_mode not in ('model', 'human', 'home'):
            raise ValueError('Unknown servo control mode')
        profile = self.cfg.get('servo_profiles', {}).get(control_mode, defaults)
        bounds = {'speed_percent': 100., 'vmax': 60., 'amax': 3000., 'jmax': 50000.}
        for key, maximum in bounds.items():
            value = profile[key]
            if not np.isfinite(value) or not 0 < value <= maximum:
                raise ValueError(f'Invalid servo profile {control_mode}.{key}: {value}')
        state, mode = self.controller_status()
        print(f'使能前检查：伺服状态={state}（0停止/1就绪/2报警/3运行），模式={mode}（0示教/1远程/2运行）', flush=True)
        if state == 2:
            raise RuntimeError('机械臂处于报警状态(2)，请先在控制器上确认原因；程序不会自动清错或上下电')
        if state not in (0, 1, 3):
            raise RuntimeError(f'未知伺服状态 {state}，拒绝使能')
        if state == 3 and mode != 2:
            raise RuntimeError(f'机械臂已上电，但当前模式={mode}，不是运行模式(2)；请先检查控制器模式')
        newly_connected = False
        if self.servo is None:
            self.servo = self.sdk.connect_robot(self.cfg["robot_ip"], "7000")
            if self.servo <= 0:
                self.servo = None
                raise RuntimeError("Could not connect to robot servo port 7000")
            newly_connected = True
        try:
            if state in (0, 1):
                # Real controller rejects a redundant ready request in state 1.
                # Only stopped state 0 needs this transition; always read it back.
                if state == 0:
                    self.checked(self.sdk.set_servo_state, self.ctrl, 1)
                self.wait_servo_state(1)
                if mode != 2:
                    self.checked(self.sdk.set_current_mode, self.ctrl, 2)
                self.wait_controller_mode(2)
                self.wait_servo_state(1)
                self.checked(self.sdk.set_speed, self.ctrl, int(profile['speed_percent']))
                print('上电前已确认：伺服就绪(1)、运行模式(2)。请求上电一次。', flush=True)
                self.power_on_once()
            # Already-powered state 3 cannot accept set_servo_state(..., 1).
            # Still check open_servoJ: an occupied/rejected channel is never ignored.
            self.checked(self.sdk.set_speed, self.ctrl, int(profile['speed_percent']))
            self.checked(self.sdk.open_servoJ, self.servo,
                         [float(profile['vmax'])] * 7, [float(profile['amax'])] * 7,
                         [float(profile['jmax'])] * 7)
            self.servo_open = True
            self.last_sent_q = None
            self.human_controller = None
            if control_mode == 'human' and self.cfg.get('human_control', {}).get('mode') == 'original':
                # Match the verified teleop's post-open settling interval before
                # sampling the robot/hand handover anchors; no targets sent here.
                time.sleep(.2)
            print(f'伺服参数 {control_mode}：速度设置={profile["speed_percent"]}%, '
                  f'vmax={profile["vmax"]}°/s, amax={profile["amax"]}°/s², '
                  f'jmax={profile["jmax"]}°/s³', flush=True)
        except Exception:
            # Failed acknowledgement is not evidence of either power state.
            # Inspect once for diagnosis; never retry or open servoJ here.
            try:
                failed_state, failed_mode = self.controller_status()
                print(f'使能失败后的只读状态：伺服={failed_state}，模式={failed_mode}；'
                      '未继续打开servoJ，不自动重试上电。', flush=True)
            except Exception as status_error:
                print(f'使能失败后状态也无法读取：{status_error}；请检查控制器和连接。', flush=True)
            if newly_connected:
                self.sdk.disconnect_robot(self.servo)
                self.servo = None
            raise

    def send_human(self, target, measured_q, dt):
        if not self.servo_open:
            raise RuntimeError('Servo stream is not enabled')
        if self.cfg['human_control'].get('mode') == 'teleop':
            if not np.isfinite(target).all():
                raise RuntimeError('人工遥操目标无效，已暂停')
            previous = getattr(self, 'last_sent_q', None)
            seed = measured_q if previous is None else previous
            q = self.kinematics.ikine(target, seed)
            if q is None or np.shape(q) != (7,) or not np.isfinite(q).all():
                raise RuntimeError('人工遥操逆解失败，已暂停')
            q = np.round(q, 4)
            limits = self.kinematics.joint_limits
            if np.any(np.radians(q) < limits['lower']) or np.any(np.radians(q) > limits['upper']):
                raise RuntimeError('人工遥操目标超过关节限位，已暂停')
            # Match the original teleop's branch-jump protection, not DAgger's
            # 2-degree measured tracking gate or the experimental governor.
            maximum_jump = self.cfg['human_control']['max_ik_jump_deg']
            if not 0 < maximum_jump <= 40. or np.max(np.abs(q - seed)) > maximum_jump:
                raise RuntimeError('人工遥操逆解发生大幅关节跳变，已暂停')
            pose = self.kinematics.fkine(q, unit='degrees')
            self.checked(self.sdk.set_servoJ_pos, self.servo, q.tolist())
            self.last_sent_q = q.copy()
            return q, pose
        if getattr(self, 'human_controller', None) is None:
            self.human_controller = HumanController(self.kinematics, measured_q, self.cfg)
        q, pose = self.human_controller.propose(target, measured_q, dt)
        self.checked(self.sdk.set_servoJ_pos, self.servo, q.tolist())
        self.human_controller.commit()
        self.last_sent_q = q.copy()
        return q, pose

    def start_original_teleop(self, sensor, writer, generation, task_anchor,
                              robot_anchor, hand_anchor, measured_q):
        import hashlib
        from original_teleop import OriginalTeleop
        import TL_arm_control_teleop_node as legacy
        from tl_kinematics import RobotKinematics
        if not self.servo_open or getattr(self, 'original_teleop', None) is not None:
            raise RuntimeError('原遥操启动状态不正确，拒绝重复控制通道')
        # The legacy IK thread owns its Pinocchio Data; observation FK has a
        # different instance to avoid races on mutable kinematic model buffers.
        kinematics = RobotKinematics(str(self.base / '../models/TCB710_06N_urdf/urdf/TCB710_06N_urdf.urdf'),
                                    'tl_robot_link0', 'tl_robot_link_end', publish_ik_values=False)
        source = Path(legacy.__file__)
        writer.metadata['original_teleop_source'] = {
            'file': str(source), 'sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
            'worker': 'ArmTeleopNode._ik_worker', 'world_translation_offset_m': legacy.EEF_CORRECTION.tolist(),
            'bounded_ik': self.cfg['human_control'].get('bounded_ik', False)}
        writer._metadata()
        self.original_teleop = OriginalTeleop(self, sensor, writer, self.cfg, generation,
            task_anchor, robot_anchor, hand_anchor, measured_q, legacy, kinematics)
        self.original_teleop.start()

    def send(self, target, measured_q):
        if not self.servo_open:
            raise RuntimeError("Servo stream is not enabled")
        # Retry smaller Cartesian moves, retaining the last command's IK branch.
        # Never clip a joint solution and mislabel it as the full Cartesian target.
        current = self.kinematics.fkine(measured_q, unit="degrees")
        rotation = Rotation.from_matrix(current[:3, :3].T @ target[:3, :3]).as_rotvec()
        limits = self.kinematics.joint_limits
        failure = "IK failed; paused without sending this target"
        previous = getattr(self, 'last_sent_q', None)
        seed = measured_q if previous is None else previous
        for scale in (1., .5, .25, .125, .0625):
            candidate = current.copy()
            candidate[:3, 3] += scale * (target[:3, 3] - current[:3, 3])
            candidate[:3, :3] = current[:3, :3] @ Rotation.from_rotvec(scale * rotation).as_matrix()
            if not self.cfg['min_z_m'] <= candidate[2, 3] <= self.cfg['max_z_m']:
                continue
            q = self.kinematics.ikine(candidate, seed)
            if q is None or not np.isfinite(q).all():
                continue
            # Validate the rounded values actually sent to the SDK as well.
            q = np.round(q, 4)
            rad = np.radians(q)
            if np.any(rad < limits["lower"]) or np.any(rad > limits["upper"]):
                failure = "IK target exceeds joint limits"
                continue
            step = np.abs(q - measured_q)
            index = int(np.argmax(step))
            if step[index] > self.cfg["max_joint_step_deg"]:
                failure = (f'IK joint step exceeds the configured limit: J{index + 1}, '
                           f'{step[index]:.3f}deg > {self.cfg["max_joint_step_deg"]:.3f}deg, '
                           f'target_scale={scale:g}; measured={measured_q.tolist()}, target={q.tolist()}')
                continue
            if previous is not None:
                command_step = np.abs(q - previous)
                command_index = int(np.argmax(command_step))
                if command_step[command_index] > self.cfg['max_joint_step_deg']:
                    failure = (f'Adjacent command joint step exceeds limit: J{command_index + 1}, '
                               f'{command_step[command_index]:.3f}deg > '
                               f'{self.cfg["max_joint_step_deg"]:.3f}deg, target_scale={scale:g}')
                    continue
            self.checked(self.sdk.set_servoJ_pos, self.servo, q.tolist())
            self.last_sent_q = q.copy()
            return q, candidate
        raise RuntimeError(failure + "; bounded Cartesian retries exhausted, no target sent")

    def send_model_sample(self, q, measured_q):
        """A complete waypoint is interpolated by ModelMotion, not shortened."""
        if not self.servo_open:
            raise RuntimeError('Servo stream is not enabled')
        q = np.asarray(q, dtype=float)
        if q.shape != (7,) or not np.isfinite(q).all():
            raise RuntimeError('Invalid model interpolation sample')
        limits = self.kinematics.joint_limits
        if np.any(np.radians(q) < limits['lower']) or np.any(np.radians(q) > limits['upper']):
            raise RuntimeError('Model sample exceeds URDF joint limits')
        previous = getattr(self, 'last_sent_q', None)
        previous = measured_q if previous is None else previous
        max_step = (self.cfg['servo_profiles']['model']['vmax'] *
                    self.cfg['model_execution']['servo_period_seconds'])
        if np.max(np.abs(q - previous)) > max_step + 1e-7:
            raise RuntimeError('Model interpolation sample exceeds velocity bound')
        if np.max(np.abs(q - measured_q)) > 40.:
            raise RuntimeError('Model joint tracking error exceeds original 40deg branch limit')
        # The IK endpoint may be clipped yet its relaxed solution or joint-space
        # interpolation can still dip below the table plane. Check actual FK of
        # every sample before handing it to the SDK.
        pose = self.kinematics.fkine(q, unit='degrees')
        measured_pose = self.kinematics.fkine(measured_q, unit='degrees')
        lower, upper = self.cfg['min_z_m'], self.cfg['max_z_m']
        tolerance = self.cfg.get('model_height_guard', {}).get('measured_tolerance_m', 0.)
        if not lower - tolerance <= measured_pose[2, 3] <= upper + tolerance:
            raise RuntimeError('Model measured height outside workspace; no sample sent')
        if not lower <= pose[2, 3] <= upper:
            raise RuntimeError(f'Model interpolation FK height outside workspace: z={pose[2, 3]:.4f}m; no sample sent')
        self.checked(self.sdk.set_servoJ_pos, self.servo, q.tolist())
        self.last_sent_q = q.copy()

    def pause(self):
        runner = getattr(self, 'original_teleop', None)
        if runner is not None:
            runner.stop_motion()
        try:
            if self.servo_open:
                self.checked(self.sdk.close_servoJ, self.servo)
                self.servo_open = False
        finally:
            if runner is not None:
                runner.join()
                self.original_teleop = None
        self.last_sent_q = None
        self.human_controller = None

    def close(self):
        try:
            self.pause()
        finally:
            for fd in (self.servo, self.ctrl):
                if fd is not None and fd > 0:
                    self.sdk.disconnect_robot(fd)

    def release_for_return_home(self):
        """No SDK channels remain owned by DAgger while go_home.py runs."""
        self.pause()
        for name in ('servo', 'ctrl'):
            fd = getattr(self, name)
            if fd is not None and fd > 0:
                self.checked(self.sdk.disconnect_robot, fd)
                setattr(self, name, None)

    def home_on_existing_connection(self, target, timeout, stop_requested):
        """Same home joint target/20deg/s interpolation, keeping port 6001 alive."""
        target = np.asarray(target, dtype=float)
        limits = self.kinematics.joint_limits
        if (target.shape != (7,) or not np.isfinite(target).all()
                or np.any(np.radians(target) < limits['lower'])
                or np.any(np.radians(target) > limits['upper'])):
            raise ValueError('Invalid home joint target')
        if stop_requested():
            raise RuntimeError('回零取消：踏板连接丢失')
        self.pause()
        started = time.monotonic()
        try:
            self.enable('home')
            initial, _ = self.query()
            steps = int(np.max(np.abs(target - initial)) / (20. * .01)) + 1
            for index in range(1, steps + 1):
                if stop_requested():
                    raise RuntimeError('回零取消：踏板连接丢失')
                if time.monotonic() - started >= timeout:
                    raise TimeoutError('回零超时')
                q = initial + (index / steps) * (target - initial)
                self.checked(self.sdk.set_servoJ_pos, self.servo, q.tolist())
                time.sleep(.01)
            # Wait for measured arrival; sending the last waypoint is not proof.
            tolerance = self.cfg['return_home']['tolerance_deg']
            while True:
                if stop_requested():
                    raise RuntimeError('回零取消：踏板连接丢失')
                measured, _ = self.query()
                if np.max(np.abs(measured - target)) <= tolerance:
                    break
                if time.monotonic() - started >= timeout:
                    raise TimeoutError('回零未到位')
                time.sleep(.05)
        finally:
            self.pause()

    def reconnect_query(self):
        """Read-only reconnect after the external program exits; never enable."""
        if self.servo is not None or self.servo_open:
            raise RuntimeError('旧servo连接未释放，禁止回零后重新连接')
        if self.ctrl is None:
            fd = self.sdk.connect_robot(self.cfg['robot_ip'], '6001')
            if fd <= 0:
                raise RuntimeError('回零后查询连接失败，保持暂停；数据已保存')
            self.ctrl = fd
