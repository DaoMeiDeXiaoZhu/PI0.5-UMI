"""CPU-only tests of the model-space RTC protocol, with no checkpoint or SDK."""
import contextlib
import io
import unittest
from types import SimpleNamespace

import numpy as np
import torch

from model_worker import predict_rtc


class PolicySpy:
    def __init__(self):
        self.config = SimpleNamespace(device='cpu', chunk_size=50,
                                      rtc_config=SimpleNamespace(execution_horizon=16))
        self.arguments = None

    def reset(self):
        pass

    def predict_action_chunk(self, batch, **kwargs):
        self.arguments = kwargs
        if torch.is_inference_mode_enabled():
            raise AssertionError('RTC guidance cannot run under inference_mode')
        return torch.zeros(1, 50, 8)


class WorkerRTCTests(unittest.TestCase):
    def call(self, context, post=None):
        self.policy = PolicySpy()
        self.keys = {'observation.images.pika_depth_l', 'observation.images.pika_fish_l'}
        request = {'task': 'Pick snack', 'generation': 7,
                   'state': [0, 0, 0, 0, 0, 0, 1, .5], 'rtc': context}
        with contextlib.redirect_stdout(io.StringIO()):
            return predict_rtc(self.policy, lambda b: b, post or (lambda a: a), self.keys,
                               request, {k: np.zeros((224, 224, 3), np.uint8) for k in self.keys})

    def test_first_prediction_keeps_full_chunk_and_has_no_prefix(self):
        reply = self.call(None)
        self.assertTrue(reply['rtc'])
        self.assertEqual(len(reply['actions']), 50)
        self.assertEqual(reply['action_index_before'], 0)
        self.assertIsNone(self.policy.arguments['prev_chunk_left_over'])
        self.assertEqual(self.policy.arguments['inference_delay'], 0)

    def test_raw_prefix_reaches_denoiser_and_postprocessing_cannot_mutate_raw_reply(self):
        raw = np.full((40, 8), .25)
        reply = self.call({'previous_raw': raw.tolist(), 'inference_delay': 5,
                           'action_index_before': 17}, post=lambda actions: actions.add_(100))
        np.testing.assert_allclose(self.policy.arguments['prev_chunk_left_over'].numpy(), raw)
        self.assertEqual(self.policy.arguments['inference_delay'], 5)
        self.assertEqual(reply['action_index_before'], 17)
        self.assertEqual(reply['raw_actions'][0], [0.] * 8)
        self.assertEqual(reply['actions'][0], [100.] * 8)

    def test_delay_is_bounded_by_available_prefix(self):
        self.call({'previous_raw': np.zeros((3, 8)).tolist(), 'inference_delay': 20})
        self.assertEqual(self.policy.arguments['inference_delay'], 3)

    def test_guidance_window_covers_delay_longer_than_base_horizon(self):
        self.call({'previous_raw': np.zeros((45, 8)).tolist(), 'inference_delay': 20})
        self.assertEqual(self.policy.config.rtc_config.execution_horizon, 36)

    def test_bad_raw_prefix_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'leftover prefix'):
            self.call({'previous_raw': [[float('nan')] * 8], 'inference_delay': 0})


if __name__ == '__main__':
    unittest.main()
