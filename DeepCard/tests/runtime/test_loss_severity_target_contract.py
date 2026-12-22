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


class LossSeverityTargetContractTest(unittest.TestCase):
    def test_invalid_severity_values_cannot_be_truncated_or_ignored(self):
        for value in (1.5, -1., float("nan"), float("inf"), NUM_SEVERITY):
            with self.subTest(value=value):
                outputs, targets = batch()
                targets[MULTICLASS_TASKS[0]] = torch.tensor([0., value])
                with self.assertRaisesRegex(ValueError, "severity targets"):
                    MultiTaskLoss()(outputs, targets)

    def test_complex_and_misaligned_targets_are_rejected(self):
        for value in (torch.tensor([0j, 1j]), torch.tensor([[0, 1]]), torch.tensor([0])):
            with self.subTest(value=value):
                outputs, targets = batch()
                targets[MULTICLASS_TASKS[0]] = value
                with self.assertRaisesRegex(ValueError, "severity targets"):
                    MultiTaskLoss()(outputs, targets)

    def test_integral_floats_and_ignore_codes_remain_supported(self):
        outputs, targets = batch()
        targets[MULTICLASS_TASKS[0]] = torch.tensor([-100., 1.])
        loss, logs = MultiTaskLoss()(outputs, targets)
        expected = F.cross_entropy(outputs[MULTICLASS_TASKS[0]], torch.tensor([-100, 1]))
        self.assertTrue(torch.isfinite(loss))
        self.assertAlmostEqual(logs[MULTICLASS_TASKS[0]], float(expected.detach()))
