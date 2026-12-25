"""Exercise the actual collection loop with fake hardware, never robot sockets."""
import contextlib
import io
import json
import queue
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from core import CAMERAS, pose_matrix
from record import Session, shadow_rtc, HumanOnlyModel
from pedals import action_for


class FakeSensors:
    def __init__(self):
        self.hand = pose_matrix([.1, 0, .05, 0, 0, 0, 1])
        self.commands = []
        self.conflict = False
        self.stale = False

    def snapshot(self, max_age):
        if self.stale:
            raise RuntimeError("stale input")
        return {"hand_pose": self.hand.copy(), "hand": {"angle": .7, "error": False},
                "gripper": {"angle": .9, "error": False}, "sensor_timestamps": {},
                "images": {key: np.zeros((16, 16, 3), np.uint8) for key in CAMERAS}}

    def check_owners(self):
        if self.conflict:
            raise RuntimeError("competing controller")

    def publish_gripper(self, angle):
        self.commands.append(angle)


class FakeRobot:
    def __init__(self):
        self.transform = pose_matrix([.3, 0, .35, 0, 0, 0, 1])
        self.commands = []
        self.enabled = False
        self.query_count = 0
        self.original_teleop = None

    def query(self):
        self.query_count += 1
        return np.zeros(7), self.transform.copy()

    def enable(self, control_mode='model'):
        self.enabled = True
        self.control_mode = control_mode

    def pause(self):
        self.enabled = False
        self.original_teleop = None

    def start_original_teleop(self, *args):
        self.original_teleop = SimpleNamespace(error=None)

    def send(self, target, joints):
        assert self.enabled
        self.commands.append(target.copy())
        self.transform = target.copy()
        return np.zeros(7), target.copy()

    def send_human(self, target, joints, dt):
        return self.send(target, joints)


class FakeModel:
    def __init__(self):
        self.requests = queue.Queue(maxsize=1)
        self.replies = queue.Queue()

    def start_thread(self):
        pass


class SessionTests(unittest.TestCase):
    def rollout_config(self):
        self.session.cfg['pedal'].update(mode='rollout', bindings={'left':[28],'middle':[35],'right':[48]})
        self.session.cfg['task_prompt']['enabled'] = True

    def press(self, action):
        self.session.pedal_action('down')
        self.session.pedal_action(action)

    def test_rollout_one_enter_starts_and_h_toggles_both_directions_in_same_episode(self):
        self.rollout_config()
        self.press('start_or_fail')
        path = self.session.writer.path
        old_generation = self.session.mode.generation
        self.assertTrue(self.robot.enabled)
        self.assertEqual(self.session.mode.phase,'model')
        self.assertIsNone(self.session.pending_start)
        self.press('toggle_human')
        self.assertEqual(self.session.mode.phase,'human')
        self.assertEqual(self.robot.control_mode,'human')
        self.press('toggle_human')
        self.assertEqual(self.session.mode.phase,'model')
        self.assertEqual(self.robot.control_mode,'model')
        self.assertEqual(self.session.writer.path,path)
        self.assertFalse(self.session.accept_model_reply({'generation':old_generation}))

    def test_rollout_enter_finishes_failure_from_model_human_or_fault_pause(self):
        import h5py
        for phase in ('model','human','paused'):
            with self.subTest(phase=phase):
                self.first_rtc_reply()
                self.session.tick()
                self.rollout_config()
                self.session.cfg['storage_format']='umi_dagger_teleop_v2'
                if phase=='human': self.session.change('human')
                if phase=='paused': self.session.pause('sensor fault')
                self.press('start_or_fail')
                self.assertIsNone(self.session.writer)
                self.assertFalse(self.robot.enabled)
                path=self.session.last_saved_path
                meta=json.loads((path/'episode.json').read_text())
                self.assertEqual(meta['outcome'],'failure')
                self.assertTrue(meta['outcome_confirmed'])
                self.assertEqual(meta['outcome_annotation']['source'],'pedal_enter_failure')
                with h5py.File(path/'data.hdf5') as data:
                    self.assertEqual(int(data['dagger/labels/success'][()]),0)
                    self.assertTrue(data['dagger/labels/valid'][()])

    def test_rollout_b_finishes_confirmed_success(self):
        import h5py
        self.first_rtc_reply()
        self.session.tick()
        self.rollout_config()
        self.session.cfg['storage_format']='umi_dagger_teleop_v2'
        self.press('save_success')
        path=self.session.last_saved_path
        meta=json.loads((path/'episode.json').read_text())
        self.assertEqual(meta['outcome'],'success')
        self.assertTrue(meta['outcome_confirmed'])
        with h5py.File(path/'data.hdf5') as data:
            self.assertEqual(int(data['dagger/labels/success'][()]),1)
            self.assertTrue(data['dagger/labels/valid'][()])

    def test_rollout_plot_enters_only_start_on_third_press_without_task_confirmation(self):
        from plot_review import write_stage
        from test_plot_review import Process
        self.first_rtc_reply()
        self.session.tick()
        self.rollout_config()
        self.session.cfg['visualization'].update(enabled=True,show_windows=True,save_plots=False)
        with patch('plot_review.subprocess.Popen',return_value=Process()):
            self.press('save_success')
        saved=self.session.last_saved_path
        view=self.session.plot_review
        self.addCleanup(view.close)
        for stage in ('2d','3d'):
            write_stage(view.folder,stage)
            self.press('start_or_fail')
            self.assertIsNone(self.session.writer)
            self.assertFalse(self.robot.enabled)
            self.assertEqual(json.loads((saved/'episode.json').read_text())['outcome'],'success')
        write_stage(view.folder,'done')
        self.press('start_or_fail')
        self.assertIsNotNone(self.session.writer)
        self.assertIsNone(self.session.pending_start)
        self.assertEqual(self.session.mode.phase,'model')

    def test_rollout_idle_task_text_updates_next_episode_without_extra_prompt(self):
        self.rollout_config()
        self.session.keys.put('@idle_task:Pick the snack and put it in the basket')
        self.session.keys.put('@pedal:start_or_fail')
        self.session.keys.put('q')
        with patch('record.rclpy.ok',return_value=True),patch('record.threading.Thread'):
            self.session.run()
        meta=json.loads((self.session.last_saved_path/'episode.json').read_text())
        self.assertEqual(meta['task'],'Pick the snack and put it in the basket')

    def first_rtc_reply(self, count=50):
        self.session.start_episode()
        self.session.change('model')
        self.session.tick()
        request = self.model.requests.get_nowait()
        reply = {'ok': True, 'rtc': True, 'generation': request[3],
                 'action_index_before': request[4]['action_index_before'],
                 'round_trip_seconds': .1,
                 'actions': [[.001, 0, 0, 0, 0, 0, 1, .9]] * count,
                 'raw_actions': [[.25] * 8] * count}
        self.assertTrue(self.session.accept_model_reply(reply))
        return reply

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.output = contextlib.redirect_stdout(io.StringIO())
        self.output.__enter__()
        cfg = json.loads((Path(__file__).parent / "config.json").read_text())
        # Historical bounded-backend tests remain a rollback regression suite.
        cfg['model_execution']['mode'] = 'bounded'
        cfg['visualization']['enabled'] = False
        cfg['return_home']['enabled'] = False
        cfg['teleop_export']['enabled'] = False
        cfg['storage_format'] = 'native'  # Explicit legacy journal compatibility regressions.
        cfg['hdf5_only'] = False
        cfg['write_dataset_index'] = True
        cfg['task_prompt']['enabled'] = False  # Historical immediate-start regression cases.
        cfg['task_prompt']['scope'] = 'episode'
        cfg['pedal']['mode'] = 'two'  # Keep historical two-signal regression cases.
        cfg['pedal']['bindings'] = {'left': [28], 'middle': [29, 42, 47], 'right': [29, 42, 47]}
        cfg['min_z_m'] = .13
        cfg['model_height_guard']['measured_tolerance_m'] = 0.
        cfg['model_height_guard']['target_policy'] = 'bounded'
        cfg['human_control'].update(mode='continuous', hz=100., max_control_gap_seconds=.04)
        self.sensors, self.robot, self.model = FakeSensors(), FakeRobot(), FakeModel()
        self.session = Session(cfg, self.sensors, self.robot, self.model, Path(self.temp.name), "test")
        self.clock = 100.
        self.clock_patch = patch('record.time.monotonic', side_effect=lambda: self.clock)
        self.clock_patch.start()
        tick = self.session.tick
        def frame_tick():
            self.clock += 1. / cfg['fps']
            return tick()
        self.raw_tick = tick
        self.session.tick = frame_tick

    def tearDown(self):
        if self.session.writer:
            self.session.finish("test")
        self.clock_patch.stop()
        self.output.__exit__(None, None, None)
        self.temp.cleanup()

    def test_episode_starts_without_power_or_commands(self):
        self.session.start_episode()
        self.session.tick()
        self.assertFalse(self.robot.enabled)
        self.assertEqual(self.robot.commands, [])
        self.assertEqual(self.sensors.commands, [])

    def test_fixed_snack_task_is_sent_to_model_and_saved_with_episode(self):
        task = 'Take the snack from the table and place it in the basket, avoid the yellow can, the white paper ball, the brown paper cup, and the red water bottle'
        self.assertEqual(self.session.task, task)
        self.session.start_episode()
        self.session.change('model')
        self.session.tick()
        request = self.model.requests.get_nowait()
        self.assertEqual(request[2], task)
        self.assertEqual(self.session.writer.metadata['task'], task)

    def test_double_middle_save_produces_readable_file_and_repeated_save_reports_path(self):
        import h5py
        self.first_rtc_reply()
        self.session.tick()
        self.session.pedal_action('save_success')
        path = self.session.last_saved_path
        with h5py.File(path / 'data.hdf5') as data:
            self.assertEqual(len(data['timestamp']), 1)
        self.assertEqual(json.loads((path / 'episode.json').read_text())['outcome'], 'success')
        with contextlib.redirect_stdout(io.StringIO()) as output:
            self.session.pedal_action('save_success')
        self.assertIn(str(path), output.getvalue())
        self.assertIn('无需重复保存', output.getvalue())
        self.assertIsNone(self.session.writer)

    def test_plot_launch_failure_does_not_undo_successful_save(self):
        self.first_rtc_reply()
        self.session.tick()
        self.session.cfg['visualization']['enabled'] = True
        with patch('record.subprocess.Popen', side_effect=OSError('fake display failure')):
            self.session.pedal_action('save_success')
        self.assertTrue((self.session.last_saved_path / 'data.hdf5').is_file())
        self.assertIsNone(self.session.writer)

    def test_plot_enters_do_not_start_robot_until_separate_third_press(self):
        from plot_review import write_stage
        from test_plot_review import Process
        self.first_rtc_reply()
        self.session.tick()
        self.session.cfg['visualization'].update(enabled=True, show_windows=True)
        with patch('plot_review.subprocess.Popen', return_value=Process()):
            self.session.pedal_action('save_success')
        view = self.session.plot_review
        self.addCleanup(view.close)
        saved = self.session.last_saved_path
        for stage in ('2d', '3d'):
            write_stage(view.folder, stage)
            self.session.pedal_action('down')
            self.session.pedal_action('toggle_model')
            self.assertFalse(self.robot.enabled)
            self.assertIsNone(self.session.writer)
            self.assertEqual(self.session.mode.phase, 'paused')
        write_stage(view.folder, 'done')
        self.session.pedal_action('down')
        self.session.pedal_action('toggle_model')
        self.assertTrue(self.robot.enabled)
        self.assertEqual(self.session.mode.phase, 'model')
        self.assertNotEqual(self.session.writer.path, saved)

    def test_task_prompt_keeps_robot_paused_and_passes_text_to_policy_and_files(self):
        import h5py
        self.session.cfg['task_prompt']['enabled'] = True
        self.session.pedal_action('toggle_model')
        self.assertEqual(self.session.pending_start, 'model')
        self.assertIsNone(self.session.writer)
        self.assertFalse(self.robot.enabled)
        text = 'Take the red snack and place it in the basket'
        self.session.accept_task_input(text)
        path = self.session.writer.path
        self.assertEqual(json.loads((path/'instructions.json').read_text())['instruction'], text)
        self.assertEqual(self.session.writer.metadata['task'], text)
        self.session.tick()
        self.assertEqual(self.model.requests.get_nowait()[2], text)
        self.session.finish('test')
        with h5py.File(path/'data.hdf5') as data:
            self.assertEqual(data.attrs['task'], text)

    def test_empty_keyboard_enter_or_left_pedal_reuses_previous_task(self):
        self.session.cfg['task_prompt']['enabled'] = True
        self.session.pedal_action('toggle_model')
        self.session.accept_task_input('')
        self.assertEqual(self.session.task, self.session.cfg['default_task'])
        self.session.finish('test')
        self.session.task = 'Pick snack'
        self.session.pedal_action('toggle_model')
        self.assertIsNone(self.session.writer)
        self.session.pedal_action('down')
        self.session.pedal_action('toggle_model')
        self.assertIsNone(self.session.pending_start)
        self.assertEqual(self.session.writer.metadata['task'], 'Pick snack')
        self.assertTrue(self.robot.enabled)

    def test_task_is_not_reprompted_on_pause_resume_or_human_handover(self):
        self.session.cfg['task_prompt']['enabled'] = True
        self.session.pedal_action('toggle_model')
        self.session.accept_task_input('Pick snack')
        path = self.session.writer.path
        self.session.pedal_action('down')
        self.session.pedal_action('human')
        self.assertIsNone(self.session.pending_start)
        self.assertEqual(self.session.writer.path, path)
        self.assertEqual(self.session.writer.metadata['task'], 'Pick snack')

    def test_b_cancels_task_prompt_without_creating_episode(self):
        self.session.cfg['task_prompt']['enabled'] = True
        self.session.pedal_action('human')
        self.session.pedal_action('save_success')
        self.session.accept_task_input('late task')
        self.assertIsNone(self.session.pending_start)
        self.assertIsNone(self.session.writer)
        self.assertFalse(self.robot.enabled)

    def test_keyboard_thread_routes_task_only_while_prompt_is_pending(self):
        self.session.cfg['task_prompt']['enabled'] = True
        self.session.pending_start = 'model'
        with patch('builtins.input', side_effect=['Pick snack', EOFError]):
            self.session.keyboard()
        self.assertEqual(list(self.session.keys.queue), ['@task:Pick snack'])
        self.session.keys.get_nowait()
        self.session.pending_start = None
        with patch('builtins.input', side_effect=['', 'human', EOFError]):
            self.session.keyboard()
        self.assertTrue(self.session.keys.empty())

    def test_teleop_export_is_launched_after_data_is_saved_and_motion_paused(self):
        self.first_rtc_reply()
        self.session.tick()
        self.session.cfg['teleop_export']['enabled'] = True
        def launch(command, **kwargs):
            self.assertTrue(command[1].endswith('export_teleop.py'))
            self.assertEqual(self.session.mode.phase, 'paused')
            self.assertIsNone(self.session.writer)
            self.assertTrue((self.session.last_saved_path / 'data.hdf5').is_file())
        with patch('record.subprocess.Popen', side_effect=launch) as process:
            self.session.pedal_action('save_success')
        process.assert_called_once()

    def configure_fake_home(self):
        self.session.cfg['return_home']['enabled'] = True
        self.session.cfg['return_home']['backend'] = 'external'
        self.session.cfg['return_home']['expected_joints_deg'] = [0.] * 7
        order = []
        self.robot.release_for_return_home = lambda: order.append('release')
        self.robot.reconnect_query = lambda: order.append('reconnect')
        self.session.pedal = SimpleNamespace(error=None, ignore_inputs=False, ignore_before=0.)
        return order

    def test_save_finishes_before_home_and_home_is_not_recorded(self):
        self.first_rtc_reply()
        self.session.tick()
        order = self.configure_fake_home()
        def home(command, timeout, stop_requested):
            self.assertEqual(order, ['release'])
            self.assertIsNone(self.session.writer)
            self.assertFalse(self.robot.enabled)
            self.assertTrue((self.session.last_saved_path / 'data.hdf5').is_file())
            self.assertTrue(self.session.pedal.ignore_inputs)
            self.session.keys.put('@pedal:toggle_model')
            order.append('home')
        with patch('record.run_home', side_effect=home):
            self.session.pedal_action('save_success')
        self.assertEqual(order, ['release', 'home', 'reconnect'])
        self.assertEqual(self.session.mode.phase, 'paused')
        self.assertTrue(self.session.keys.empty())
        self.assertFalse(self.session.pedal.ignore_inputs)
        path = self.session.last_saved_path
        self.assertEqual(len((path / 'frames.jsonl').read_text().splitlines()), 1)
        self.assertEqual(json.loads((path / 'return_home.json').read_text())['status'], 'complete')

    def test_b_uses_existing_connection_home_after_saving(self):
        self.first_rtc_reply()
        self.session.tick()
        self.configure_fake_home()
        self.session.cfg['return_home']['backend'] = 'existing_connection'
        def home(target, timeout, stop_requested):
            self.assertIsNone(self.session.writer)
            self.assertTrue((self.session.last_saved_path / 'data.hdf5').is_file())
            self.assertFalse(stop_requested())
        self.robot.home_on_existing_connection = unittest.mock.Mock(side_effect=home)
        with patch('record.run_home') as external:
            self.session.pedal_action('save_success')
        self.robot.home_on_existing_connection.assert_called_once()
        external.assert_not_called()
        self.assertEqual(self.session.mode.phase, 'paused')

    def test_b_compact_format_keeps_only_dataset_files_and_embeds_home(self):
        import h5py
        self.first_rtc_reply()
        self.session.tick()
        self.session.cfg['storage_format'] = 'umi_dagger_teleop_v2'
        self.configure_fake_home()
        self.session.cfg['return_home']['backend'] = 'existing_connection'
        self.robot.home_on_existing_connection = unittest.mock.Mock()
        self.session.pedal_action('save_success')
        path = self.session.last_saved_path
        self.assertEqual({p.name for p in path.iterdir()}, {'data.hdf5', 'episode.json', 'instructions.json'})
        with h5py.File(path/'data.hdf5') as data:
            self.assertEqual(data['eef_pose'].shape, (1, 14))
            self.assertEqual(data['dagger/trace/eef_pose'].shape, (1, 8))
        meta = json.loads((path/'episode.json').read_text())
        self.assertEqual(meta['return_home']['status'], 'complete')
        self.assertFalse(meta['outcome_confirmed'])
        self.assertTrue((path.parent/'manifest.csv').is_file())

    def test_b_single_hdf5_keeps_labels_metadata_and_home_inside(self):
        from episode_io import load_metadata, load_rows
        self.session.cfg.update(storage_format='umi_dagger_teleop_v2',hdf5_only=True,write_dataset_index=False)
        self.first_rtc_reply()
        self.session.tick()
        self.rollout_config()
        self.configure_fake_home()
        self.session.cfg['return_home']['backend']='existing_connection'
        self.robot.home_on_existing_connection=unittest.mock.Mock()
        self.press('save_success')
        path=self.session.last_saved_path
        self.assertEqual({p.name for p in path.iterdir()},{'data.hdf5'})
        self.assertFalse((path.parent/'manifest.csv').exists())
        meta=load_metadata(path)
        self.assertEqual(meta['return_home']['status'],'complete')
        self.assertTrue(meta['outcome_confirmed'])
        self.assertEqual(meta['outcome'],'success')
        self.assertEqual(len(load_rows(path)),1)

    def test_enter_and_b_both_save_home_then_review_before_next_rollout(self):
        from episode_io import load_metadata, load_rows
        from plot_review import write_stage
        from test_plot_review import Process
        self.session.cfg.update(storage_format='umi_dagger_teleop_v2', hdf5_only=True,
                                write_dataset_index=False)
        self.rollout_config()
        self.session.cfg['task_prompt']['scope'] = 'session'
        self.configure_fake_home()
        self.session.cfg['return_home']['backend'] = 'existing_connection'
        self.session.cfg['visualization'].update(enabled=True, show_windows=True, save_plots=False)
        for action, outcome in (('start_or_fail', 'failure'), ('save_success', 'success')):
            with self.subTest(outcome=outcome):
                self.first_rtc_reply()
                self.session.tick()
                order = []
                def home(*args):
                    self.assertIsNone(self.session.writer)
                    self.assertTrue((self.session.last_saved_path / 'data.hdf5').is_file())
                    order.append('home')
                def viewer(*args, **kwargs):
                    self.assertEqual(order, ['home'])
                    order.append('plots')
                    return Process()
                self.robot.home_on_existing_connection = unittest.mock.Mock(side_effect=home)
                with patch('plot_review.subprocess.Popen', side_effect=viewer):
                    self.press(action)
                path = self.session.last_saved_path
                view = self.session.plot_review
                self.addCleanup(view.close)
                count = len(load_rows(path))
                self.assertEqual(order, ['home', 'plots'])
                self.assertEqual(load_metadata(path)['outcome'], outcome)
                self.assertEqual(load_metadata(path)['return_home']['status'], 'complete')
                self.assertEqual({p.name for p in path.iterdir()}, {'data.hdf5'})
                for stage in ('2d', '3d'):
                    write_stage(view.folder, stage)
                    self.press('start_or_fail')
                    self.assertTrue((view.folder / ('advance_' + stage)).exists())
                    self.assertIsNone(self.session.writer)
                    self.assertFalse(self.robot.enabled)
                write_stage(view.folder, 'done')
                self.press('start_or_fail')
                self.assertEqual(self.session.mode.phase, 'model')
                self.assertIsNotNone(self.session.writer)
                self.assertNotEqual(self.session.writer.path, path)
                self.assertEqual(len(load_rows(path)), count)
                self.session.finish('test')
                if self.session.plot_review is not None:
                    self.session.plot_review.close()
                    self.session.plot_review = None

    def test_session_scope_never_reprompts_between_episodes(self):
        from record import configure_session_task
        from copy import deepcopy
        cfg=deepcopy(self.session.cfg)
        cfg['task_prompt'].update(enabled=True,scope='session')
        cfg['pedal'].update(mode='rollout',bindings={'left':[28],'middle':[35],'right':[48]})
        with patch('builtins.input',return_value='Pick the snack and place it in the basket') as question:
            configure_session_task(cfg)
            session=Session(cfg,self.sensors,self.robot,FakeModel(),Path(self.temp.name),'once-test')
            for _ in range(2):
                session.pedal_action('start_or_fail')
                self.assertEqual(session.writer.metadata['task'],cfg['default_task'])
                self.assertIsNone(session.pending_start)
                session.finish('test')
            question.assert_called_once()

    def test_review_error_does_not_skip_b_home(self):
        self.first_rtc_reply()
        self.session.tick()
        self.configure_fake_home()
        self.session.cfg['return_home']['backend'] = 'existing_connection'
        self.session.cfg['teleop_export']['enabled'] = True
        self.robot.home_on_existing_connection = unittest.mock.Mock()
        with patch('review_corrections.create_review', side_effect=ValueError('review failed')):
            self.session.pedal_action('save_success')
        self.robot.home_on_existing_connection.assert_called_once()

    def test_failed_home_preserves_saved_data_and_reconnects_without_enabling(self):
        self.first_rtc_reply()
        self.session.tick()
        order = self.configure_fake_home()
        with patch('record.run_home', side_effect=RuntimeError('home failed')):
            self.assertTrue(self.session.dispatch_pedal('save_success'))
        self.assertEqual(order, ['release', 'reconnect'])
        self.assertFalse(self.robot.enabled)
        path = self.session.last_saved_path
        self.assertTrue((path / 'data.hdf5').is_file())
        self.assertEqual(json.loads((path / 'return_home.json').read_text())['status'], 'failed')

    def test_no_home_on_shutdown_empty_or_repeated_save(self):
        self.configure_fake_home()
        with patch('record.run_home') as home:
            self.session.pedal_action('save_success')  # no active episode
            self.session.start_episode()
            self.session.finish('pedal', 'success')  # zero frames
            self.session.pedal_action('save_success')
            self.first_rtc_reply()
            self.session.tick()
            self.session.finish('shutdown')
            home.assert_not_called()

    def test_home_position_is_verified_even_if_script_exits_successfully(self):
        self.first_rtc_reply()
        self.session.tick()
        self.configure_fake_home()
        self.session.cfg['return_home']['expected_joints_deg'] = [0, 0, 0, -35, 0, 0, 0]
        with patch('record.run_home'):
            self.assertTrue(self.session.dispatch_pedal('save_success'))
        audit = json.loads((self.session.last_saved_path / 'return_home.json').read_text())
        self.assertEqual(audit['status'], 'failed')
        self.assertEqual(audit['max_error_deg'], 35.)
        self.assertFalse(self.robot.enabled)

    def test_cli_task_override_is_no_longer_supported(self):
        from record import main
        with patch('sys.argv', ['record.py', '--task', 'another task']), \
                patch('record.Sensors') as sensors, contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as result:
                main()
        self.assertEqual(result.exception.code, 2)
        sensors.assert_not_called()

    def test_keyboard_starts_fixed_task_without_task_selection(self):
        self.session.cfg['input_device'] = 'keyboard'
        self.session.keys.put('another task')
        self.session.keys.put('')
        self.session.keys.put('q')
        with patch('record.rclpy.ok', return_value=True), patch('record.threading.Thread'):
            self.session.run()
        saved = json.loads(next(Path(self.temp.name).rglob('episode.json')).read_text())
        self.assertEqual(saved['task'], self.session.cfg['default_task'])
        self.assertFalse(self.robot.enabled)

    def test_reduced_ik_target_is_used_for_next_action_reference(self):
        self.first_rtc_reply()
        def reduced(target, joints):
            accepted = target.copy()
            accepted[0, 3] = .3005
            return np.zeros(7), accepted
        self.robot.send = reduced
        self.session.tick()
        self.assertAlmostEqual(self.session.command_pose[0, 3], .3005)
        self.session.finish('test')
        import h5py
        with h5py.File(next(Path(self.temp.name).rglob('data.hdf5'))) as data:
            self.assertAlmostEqual(data['command_target_pose'][0, 0], .3005)
            self.assertAlmostEqual(data['action'][0, 0], .0005)

    def test_height_clip_records_actual_target_and_action(self):
        self.robot.transform[2, 3] = .131
        self.first_rtc_reply()
        self.session.mode.actions[0] = np.array([0, 0, -.004, 0, 0, 0, 1, .9])
        self.session.tick()
        path = self.session.writer.path
        self.session.finish('test')
        row = json.loads((path / 'frames.jsonl').read_text().splitlines()[0])
        self.assertTrue(row['height_clipped'])
        self.assertAlmostEqual(row['desired_target_pose'][2], .127)
        self.assertAlmostEqual(row['command_target_pose'][2], .13)
        self.assertAlmostEqual(row['action'][2], -.001)
        self.assertAlmostEqual(self.session.command_pose[2, 3], .13)

    def test_start_check_runs_once_per_episode_and_not_on_handover(self):
        self.session.start_episode()
        path = self.session.writer.path
        self.session.change('human')
        self.assertEqual(self.robot.control_mode, 'human')
        self.session.change('model')
        self.assertEqual(self.robot.control_mode, 'model')
        checks = [json.loads(line) for line in (path / 'events.jsonl').read_text().splitlines()
                  if json.loads(line)['event'] == 'start_pose_check']
        self.assertEqual(len(checks), 1)
        self.assertTrue(checks[0]['mismatch'])

    def test_human_controls_100hz_records_30hz_and_accumulates_action_labels(self):
        self.session.start_episode()
        self.session.change('human')
        self.assertEqual(self.session.control_period(), .01)
        for _ in range(100):
            self.clock += .01
            self.sensors.hand[0, 3] += .0001
            self.raw_tick()
        self.assertEqual(len(self.robot.commands), 100)
        path = self.session.writer.path
        self.session.finish('test')
        rows = [json.loads(line) for line in (path / 'frames.jsonl').read_text().splitlines()]
        self.assertTrue(29 <= len(rows) <= 31, len(rows))
        for previous, current in zip(rows, rows[1:]):
            np.testing.assert_allclose(current['command_reference_pose'], previous['command_target_pose'])
        total = sum(row['action'][0] for row in rows)
        self.assertAlmostEqual(total, rows[-1]['command_target_pose'][0] - .3)

    def test_human_overrun_pauses_before_any_send(self):
        self.session.start_episode()
        self.session.change('human')
        self.clock += .1
        with self.assertRaisesRegex(RuntimeError, '周期超时'):
            self.raw_tick()
        self.assertEqual(self.robot.commands, [])

    def test_model_cadence_is_unchanged_after_handover(self):
        self.session.start_episode()
        self.session.change('human')
        self.session.change('model')
        self.assertAlmostEqual(self.session.control_period(), 1. / 30.)

    def test_teleop_mode_uses_full_hand_target_and_records_full_increment(self):
        self.session.cfg['human_control'].update(mode='teleop', hz=30., max_control_gap_seconds=.1)
        self.session.start_episode()
        self.session.change('human')
        self.sensors.hand[0, 3] += .02
        self.session.tick()
        self.assertAlmostEqual(self.robot.commands[-1][0, 3], .32)
        self.assertAlmostEqual(self.session.control_period(), 1. / 30.)
        path = self.session.writer.path
        self.session.finish('test')
        row = json.loads((path / 'frames.jsonl').read_text().splitlines()[0])
        self.assertAlmostEqual(row['action'][0], .02)

    def test_manual_teleop_does_not_apply_dagger_height_or_anchor_boundaries(self):
        self.session.cfg['human_control'].update(mode='teleop', hz=30., max_control_gap_seconds=.1)
        self.session.start_episode()
        self.session.change('human')
        self.sensors.hand[0, 3] += .6
        self.sensors.hand[2, 3] -= .23
        self.session.tick()
        self.assertAlmostEqual(self.robot.commands[-1][0, 3], .9)
        self.assertAlmostEqual(self.robot.commands[-1][2, 3], .12)

    def test_original_worker_bypasses_main_loop_queries_and_stops_before_model_handover(self):
        self.session.cfg['human_control']['mode'] = 'original'
        self.session.start_episode()
        self.session.change('human')
        self.assertIsNotNone(self.robot.original_teleop)
        count = self.robot.query_count
        self.session.tick()
        self.assertEqual(self.robot.query_count, count)
        self.assertEqual(self.robot.commands, [])
        self.session.change('model')
        self.assertIsNone(self.robot.original_teleop)
        self.assertEqual(self.robot.control_mode, 'model')

    def test_human_only_rejects_model_before_enabling_robot(self):
        self.session.model = HumanOnlyModel()
        self.assertTrue(self.session.dispatch_pedal('model'))
        self.assertFalse(self.robot.enabled)
        self.assertEqual(self.robot.commands, [])
        self.assertEqual(self.session.mode.phase, 'paused')

    def test_shadow_exercises_guided_prediction_without_enabling_or_sending(self):
        class ShadowModel:
            def __init__(self):
                self.contexts = []
            def predict(self, snapshot, state, task, generation, context):
                self.contexts.append(context)
                return {'rtc': True, 'generation': generation, 'action_index_before': 0,
                        'actions': [[.001, 0, 0, 0, 0, 0, 1, .9]] * 50,
                        'raw_actions': [[.25] * 8] * 50}
        model = ShadowModel()
        result = shadow_rtc(model, self.sensors, self.robot, self.session.cfg)
        self.assertTrue(result['rtc_guidance_checked'])
        self.assertFalse(result['motion_enabled'])
        self.assertIsNone(model.contexts[0])
        self.assertEqual(len(model.contexts[1]['previous_raw']), 50)
        self.assertFalse(self.robot.enabled)
        self.assertEqual(self.robot.commands, [])
        self.assertEqual(self.sensors.commands, [])

    def test_rtc_prefetch_runs_while_old_actions_are_still_being_dispatched(self):
        self.first_rtc_reply()
        for _ in range(5):
            self.session.tick()
        self.assertEqual(len(self.session.mode.actions), 45)
        self.assertTrue(self.model.requests.empty())
        self.session.tick()
        request = self.model.requests.get_nowait()
        context = request[4]
        self.assertEqual(len(context['previous_raw']), 45)
        self.assertEqual(context['previous_raw'][0], [.25] * 8)
        self.assertEqual(context['action_index_before'], 5)
        self.assertEqual(len(self.robot.commands), 6)
        for _ in range(3):
            self.session.tick()
        reply = {'ok': True, 'rtc': True, 'generation': request[3],
                 'action_index_before': 5, 'round_trip_seconds': .2,
                 'actions': [[i * .001, 0, 0, 0, 0, 0, 1, .9] for i in range(50)],
                 'raw_actions': [[float(i)] * 8 for i in range(50)]}
        self.session.accept_model_reply(reply)
        self.assertEqual(len(self.session.mode.actions), 46)
        np.testing.assert_allclose(self.session.mode.actions[0], reply['actions'][4])
        np.testing.assert_allclose(self.session.mode.raw_actions[0], reply['raw_actions'][4])

    def test_rtc_queue_exhaustion_holds_and_does_not_skip_unexecuted_time(self):
        self.first_rtc_reply(count=2)
        self.session.tick()
        request = self.model.requests.get_nowait()
        self.session.tick()
        for _ in range(5):
            self.session.tick()
        self.assertEqual(len(self.robot.commands), 2)
        self.assertEqual(self.session.mode.committed, 2)
        reply = {'ok': True, 'rtc': True, 'generation': request[3],
                 'action_index_before': 0, 'round_trip_seconds': 3.,
                 'actions': [[.001, 0, 0, 0, 0, 0, 1, .9]] * 50,
                 'raw_actions': [[0.] * 8] * 50}
        self.session.accept_model_reply(reply)
        self.assertEqual(len(self.session.mode.actions), 48)

    def test_inflight_rtc_reply_is_ignored_after_human_takeover_and_model_resume(self):
        self.first_rtc_reply(count=2)
        self.session.tick()
        request = self.model.requests.get_nowait()
        reply = {'ok': True, 'rtc': True, 'generation': request[3]}
        self.session.change('human')
        self.assertFalse(self.session.accept_model_reply(reply))
        self.session.tick()
        self.session.change('model')
        self.assertFalse(self.session.accept_model_reply(reply))
        self.session.tick()
        new_request = self.model.requests.get_nowait()
        self.assertIsNone(new_request[4]['previous_raw'])
        self.assertEqual(new_request[4]['action_index_before'], 0)

    def test_failed_robot_dispatch_does_not_advance_rtc_progress(self):
        self.first_rtc_reply()
        def fail(*args):
            raise RuntimeError('SDK dispatch failed')
        self.robot.send = fail
        with self.assertRaisesRegex(RuntimeError, 'SDK dispatch failed'):
            self.session.tick()
        self.assertEqual(self.session.mode.committed, 0)
        self.assertEqual(len(self.session.mode.actions), 50)

    def test_hand_takeover_reanchors_after_model_movement_and_saves_labels(self):
        self.session.start_episode()
        self.session.change("model")
        self.session.tick()
        self.assertEqual(self.robot.commands, [])
        generation = self.session.mode.generation
        self.session.mode.accept(generation, [[.001, 0, 0, 0, 0, 0, 1, .9]])
        self.session.tick()
        self.sensors.hand[:3, 3] += [0, 0, .2]
        self.session.change("human")
        at_handover = self.robot.transform.copy()
        self.session.tick()
        np.testing.assert_allclose(self.robot.transform, at_handover, atol=1e-12)
        self.sensors.hand[0, 3] += .001
        self.session.tick()
        self.assertAlmostEqual(self.robot.transform[0, 3] - at_handover[0, 3], .001)
        path = self.session.writer.path
        self.session.finish("operator")
        rows = [json.loads(line) for line in (path / "frames.jsonl").read_text().splitlines()]
        self.assertEqual([r["intervention"] for r in rows], [False, True, True])
        self.assertEqual(self.session.mode.actions, [])

    def test_pause_stops_outputs_and_stale_inputs_never_dispatch(self):
        self.session.start_episode()
        self.session.change("human")
        self.session.tick()
        previous = len(self.robot.commands)
        self.session.pause()
        self.session.tick()
        self.assertEqual(len(self.robot.commands), previous)
        self.session.change("human")
        self.sensors.stale = True
        with self.assertRaises(RuntimeError):
            self.session.tick()
        self.assertEqual(len(self.robot.commands), previous)

    def test_conflict_refuses_arming(self):
        self.session.start_episode()
        self.sensors.conflict = True
        with self.assertRaises(RuntimeError):
            self.session.change("human")
        self.assertFalse(self.robot.enabled)
        self.assertEqual(self.robot.commands, [])

    def test_pedal_press_pauses_before_long_hold_or_release_action(self):
        self.session.pedal_action('down')
        self.session.pedal_action('model')
        generation = self.session.mode.generation
        self.session.mode.accept(generation, [[.001, 0, 0, 0, 0, 0, 1, .9]])
        self.session.pedal_action('down')
        self.session.tick()
        self.assertFalse(self.robot.enabled)
        self.assertEqual(self.robot.commands, [])
        self.assertFalse(self.session.mode.accept(generation, [[.001, 0, 0, 0, 0, 0, 1, .9]]))
        self.session.pedal_action('pause')
        self.assertEqual(self.session.mode.phase, 'paused')

    def test_single_left_toggles_using_phase_before_immediate_press_pause(self):
        self.session.pedal_action('down')
        self.session.pedal_action('toggle_model')
        self.assertEqual(self.session.mode.phase, 'model')
        path = self.session.writer.path
        self.session.pedal_action('down')
        self.assertEqual(self.session.mode.phase, 'paused')
        self.session.pedal_action('toggle_model')
        self.assertEqual(self.session.mode.phase, 'paused')
        self.assertFalse(self.robot.enabled)
        self.session.pedal_action('down')
        self.session.pedal_action('toggle_model')
        self.assertEqual(self.session.mode.phase, 'model')
        self.assertEqual(self.session.writer.path, path)

    def test_pause_waiting_for_human_records_no_frames_or_motion(self):
        self.first_rtc_reply()
        self.session.tick()
        self.session.pause('left pedal')
        sent = len(self.robot.commands)
        with patch.object(self.session.writer, 'append') as append:
            for _ in range(150):
                self.session.tick()
            append.assert_not_called()
        self.assertEqual(len(self.robot.commands), sent)
        self.assertEqual(self.session.mode.phase, 'paused')

    def test_three_single_pedals_handover_resume_and_save(self):
        bindings = {'left': [28], 'middle': [29, 42, 47], 'right': [30]}
        def tap(side):
            self.session.pedal_action('down')
            self.session.pedal_action(action_for(bindings[side], 1, bindings, 'single'))
        tap('left')
        tap('middle')
        self.assertEqual(self.session.mode.phase, 'human')
        self.session.tick()
        path = self.session.writer.path
        tap('left')
        self.assertEqual(self.session.mode.phase, 'model')
        tap('right')
        self.assertIsNone(self.session.writer)
        self.assertFalse(self.robot.enabled)
        self.assertEqual(json.loads((path / 'episode.json').read_text())['outcome'], 'success')

    def test_single_left_pauses_human_only_without_attempting_model_enable(self):
        self.session.model.human_only = True
        self.session.pedal_action('down')
        self.session.pedal_action('human')
        self.session.pedal_action('down')
        self.session.pedal_action('toggle_model')
        self.assertEqual(self.session.mode.phase, 'paused')
        self.assertFalse(self.robot.enabled)

    def test_pedal_handover_save_and_next_episode_need_no_keyboard(self):
        def tap(side, count):
            pedal = self.session.cfg['pedal']
            self.session.pedal_action('down')
            return self.session.pedal_action(action_for(pedal['bindings'][side], count,
                                                       pedal['bindings'], pedal['mode']))

        tap('left', 1)
        tap('left', 2)
        self.assertEqual(self.session.mode.phase, 'paused')
        tap('middle', 1)
        self.session.tick()
        path = self.session.writer.path
        tap('right', 2)
        self.assertIsNone(self.session.writer)
        self.assertFalse(self.robot.enabled)
        meta = json.loads((path/'episode.json').read_text())
        self.assertEqual(meta['outcome'], 'success')
        self.assertEqual(meta['correction_frames'], 1)
        tap('left', 1)
        self.assertNotEqual(self.session.writer.path, path)

    def test_failed_enable_from_pedal_keeps_session_paused_with_model_retained(self):
        def fail(mode):
            raise RuntimeError('set_servo_poweron failed: -1 (RECEIVE_FAILED)')
        self.robot.enable = fail
        self.assertTrue(self.session.dispatch_pedal('human'))
        self.assertEqual(self.session.mode.phase, 'paused')
        self.assertIs(self.session.model, self.model)
        self.assertIsNotNone(self.session.writer)
        self.assertEqual(self.robot.commands, [])
        self.assertEqual(self.session.writer.count, 0)

    def test_enter_retries_failed_zero_frame_start_instead_of_ending_empty_episode(self):
        self.rollout_config()
        original_enable = self.robot.enable
        self.robot.enable = unittest.mock.Mock(side_effect=RuntimeError('power-on not confirmed'))
        self.assertTrue(self.session.dispatch_pedal('start_or_fail'))
        writer = self.session.writer
        self.assertEqual(writer.count, 0)
        self.assertEqual(self.session.mode.phase, 'paused')
        self.assertIsNone(self.session.last_saved_path)
        # Further failed explicit retries do not close or recreate the writer.
        self.assertTrue(self.session.dispatch_pedal('start_or_fail'))
        self.assertIs(self.session.writer, writer)
        self.robot.enable = original_enable
        self.press('start_or_fail')
        self.assertIs(self.session.writer, writer)
        self.assertEqual(self.session.mode.phase, 'model')
        self.assertIsNone(self.session.startup_retry_target)
        # After a successful start, Enter still means failure end, even if
        # pressed before the first model result has arrived.
        self.press('start_or_fail')
        self.assertIsNone(self.session.writer)
        self.assertEqual(self.session.last_saved_path, writer.path)

    def test_lost_pedal_dispatch_still_terminates(self):
        with self.assertRaisesRegex(RuntimeError, 'unplugged'):
            self.session.dispatch_pedal('fault:unplugged')
        self.assertFalse(self.robot.enabled)

    def test_recoverable_usb_loss_preserves_model_writer_and_requires_fresh_input(self):
        self.rollout_config()
        self.first_rtc_reply()
        self.session.tick()
        writer = self.session.writer
        self.session.pedal = SimpleNamespace(error='USB lost')
        self.assertTrue(self.session.dispatch_pedal('disconnected:USB lost'))
        self.assertIs(self.session.writer, writer)
        self.assertIs(self.session.model, self.model)
        self.assertFalse(self.robot.enabled)
        for old_action in ('start_or_fail', 'toggle_human', 'save_success'):
            self.session.dispatch_pedal(old_action)
            self.assertIs(self.session.writer, writer)
            self.assertFalse(self.robot.enabled)
        self.session.pedal.error = None
        self.session.dispatch_pedal('reconnected')
        self.assertFalse(self.robot.enabled)
        self.assertIs(self.session.writer, writer)
        self.press('toggle_human')
        self.assertEqual(self.session.mode.phase, 'human')

    def test_saved_episode_usb_loss_keeps_plot_stage_and_enter_starts_next_without_reload(self):
        from plot_review import write_stage
        from test_plot_review import Process
        self.rollout_config()
        self.session.cfg['task_prompt']['scope'] = 'session'
        self.first_rtc_reply()
        self.session.tick()
        self.session.cfg['visualization'].update(enabled=True, show_windows=True, save_plots=False)
        with patch('plot_review.subprocess.Popen', return_value=Process()):
            self.press('save_success')
        saved = self.session.last_saved_path
        view = self.session.plot_review
        self.addCleanup(view.close)
        write_stage(view.folder, '2d')
        self.press('start_or_fail')
        self.assertTrue((view.folder/'advance_2d').exists())
        self.session.pedal = SimpleNamespace(error='USB lost')
        self.assertTrue(self.session.dispatch_pedal('disconnected:USB lost'))
        self.assertIs(self.session.plot_review, view)
        self.assertIs(self.session.model, self.model)
        self.assertIsNone(self.session.writer)
        self.session.pedal.error = None
        self.session.dispatch_pedal('reconnected')
        self.assertFalse(self.robot.enabled)
        write_stage(view.folder, '3d')
        self.press('start_or_fail')
        self.assertIsNone(self.session.writer)
        write_stage(view.folder, 'done')
        self.press('start_or_fail')
        self.assertEqual(self.session.mode.phase, 'model')
        self.assertNotEqual(self.session.writer.path, saved)
        self.assertIs(self.session.model, self.model)

    def test_lost_or_unknown_pedal_cannot_resume_robot(self):
        self.session.pedal_action('down')
        self.session.pedal_action('human')
        self.session.pedal_action('down')
        self.session.pedal_action('unknown')
        self.assertFalse(self.robot.enabled)
        with self.assertRaises(RuntimeError):
            self.session.pedal_action('fault:unplugged')
        self.assertFalse(self.robot.enabled)


if __name__ == "__main__":
    unittest.main()
