import unittest

import torch
from torch.nn import functional as F

from DeepCard.config import BINARY_TASKS, MULTICLASS_TASKS, NUM_SEVERITY
from DeepCard.losses import MultiTaskLoss


def batch(dtype=torch.float32):
    outputs = {t: torch.zeros(2, NUM_SEVERITY, dtype=dtype, requires_grad=True)
               for t in MULTICLASS_TASKS}
    outputs.update({t: torch.zeros(2, dtype=dtype, requires_grad=True) for t in BINARY_TASKS})
    return outputs, {t: torch.tensor([0, 1]) for t in outputs}


class LossLowPrecisionWeightsTest(unittest.TestCase):
    def test_large_valid_weights_match_float32_losses_and_keep_finite_gradients(self):
        weights = {t: torch.full((NUM_SEVERITY,), 100000.) for t in MULTICLASS_TASKS}
        positives = {t: torch.tensor(100000.) for t in BINARY_TASKS}
        objective = MultiTaskLoss(class_weights=weights, pos_weights=positives)
        reference_outputs, reference_targets = batch()
        reference, _ = objective(reference_outputs, reference_targets)
        for dtype in (torch.float16, torch.bfloat16):
            with self.subTest(dtype=dtype):
                outputs, targets = batch(dtype)
                loss, logs = objective(outputs, targets)
                self.assertEqual(loss.dtype, torch.float32)
                self.assertTrue(torch.isfinite(loss))
                torch.testing.assert_close(loss, reference)
                loss.backward()
                self.assertTrue(all(torch.isfinite(output.grad).all() for output in outputs.values()))
                self.assertTrue(all(torch.isfinite(torch.tensor(value)) for value in logs.values()))
