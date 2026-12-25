"""USB rediscovery and parent IPC without touching input devices or a robot."""
import contextlib
import errno
import io
import json
from pathlib import Path
import queue
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from pedals import EVENT, read_input_events, reader_with_reconnect
from record import PedalInput


class PedalReconnectTests(unittest.TestCase):
    def test_nonblocking_race_and_interruption_do_not_disconnect(self):
        for exc in (BlockingIOError(errno.EAGAIN, 'Try again'), InterruptedError()):
            with self.subTest(exc=type(exc).__name__), patch('pedals.os.read', side_effect=exc):
                self.assertIsNone(read_input_events(10, 'event17'))
        payload = EVENT.pack(1, 0, 1, 28, 1)
        with patch('pedals.os.read', return_value=payload):
            self.assertEqual(read_input_events(10, 'event17'), payload)

    def test_actual_device_loss_keeps_identity_and_remains_recoverable(self):
        with patch('pedals.os.read', side_effect=OSError(errno.ENODEV, 'No such device')):
            with self.assertRaises(OSError) as error:
                read_input_events(10, 'event17')
        self.assertEqual(error.exception.errno, errno.ENODEV)
        self.assertIn('event17', str(error.exception))
        with patch('pedals.os.read', return_value=b''):
            with self.assertRaisesRegex(RuntimeError, '脚踏断开.*event17.*EOF'):
                read_input_events(10, 'event17')

    def test_rediscovery_waits_for_missing_device_and_handles_second_disconnect(self):
        attempts = []
        def read(*args, on_ready):
            attempts.append(1)
            if len(attempts) == 2:
                raise RuntimeError('没有开放脚踏输入设备，请在桌面终端运行')
            on_ready()
            if len(attempts) in (1, 3):
                raise OSError(errno.ENODEV, 'No such device')
        with patch('pedals.reader', side_effect=read), patch('pedals.wait_reconnect', return_value=True), \
                patch('pedals.emit') as emit:
            reader_with_reconnect(Path('/fake/config.json'))
        self.assertEqual(len(attempts), 4)
        self.assertEqual([c.kwargs['event'] for c in emit.call_args_list], ['disconnected', 'disconnected'])

    def test_owner_exit_stops_rediscovery(self):
        with patch('pedals.reader', side_effect=OSError(errno.ENODEV, 'No such device')) as read, \
                patch('pedals.wait_reconnect', return_value=False), patch('pedals.emit'):
            reader_with_reconnect(Path('/fake/config.json'))
        read.assert_called_once()

    def test_configuration_error_still_fails_instead_of_retrying(self):
        with patch('pedals.reader', side_effect=ValueError('duplicate bindings')), \
                patch('pedals.wait_reconnect') as wait:
            with self.assertRaisesRegex(ValueError, 'duplicate bindings'):
                reader_with_reconnect(Path('/fake/config.json'))
        wait.assert_not_called()

    def test_parent_cancels_old_keys_then_announces_restoration(self):
        reader = PedalInput.__new__(PedalInput)
        reader.events = queue.Queue()
        reader.events.put('@pedal:start_or_fail')
        reader.events.put('@pedal:down')
        reader.events.put('@task:unchanged')
        reader.ignore_inputs, reader.ignore_before = False, 0.
        reader.calibrate, reader.learned, reader.error = False, None, None
        reader.recovering = False
        reader.ready, reader.stopped = threading.Event(), threading.Event()
        reader.stopped.set()
        events = [dict(event='disconnected', reason='USB lost'),
                  dict(event='ready', message='ready'),
                  dict(event='action', action='start_or_fail', clicks=1, chord=[28], pressed_at=9.),
                  dict(event='down', pressed_at=11.),
                  dict(event='action', action='start_or_fail', clicks=1, chord=[28], pressed_at=11.)]
        reader.process = SimpleNamespace(stdout=io.StringIO('\n'.join(json.dumps(e) for e in events)))
        with patch('record.time.monotonic', return_value=10.), contextlib.redirect_stdout(io.StringIO()):
            reader._read()
        self.assertEqual(reader.error, 'USB lost')  # Latched until main-loop acknowledgement.
        self.assertFalse(reader.recovering)
        self.assertEqual(list(reader.events.queue), ['@task:unchanged', '@pedal:disconnected:USB lost',
                         '@pedal:reconnected', '@pedal:down', '@pedal:start_or_fail'])
