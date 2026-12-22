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


class IgnoredSeverityBatchesTest(unittest.TestCase):
    def test_all_ignored_severity_tasks_have_finite_zero_gradients(self):
        outputs, targets = batch()
        for task in MULTICLASS_TASKS:
            targets[task].fill_(-100)
            with torch.no_grad():
                outputs[task].fill_(float("nan"))
        loss, logs = MultiTaskLoss()(outputs, targets)
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(all(logs[t] == 0 for t in MULTICLASS_TASKS))
        loss.backward()
        for task in MULTICLASS_TASKS:
            torch.testing.assert_close(outputs[task].grad, torch.zeros_like(outputs[task]))

    def test_partly_ignored_targets_keep_cross_entropy_normalization(self):
        outputs, targets = batch()
        task = MULTICLASS_TASKS[0]
        targets[task] = torch.tensor([-100, 1])
        _, logs = MultiTaskLoss()(outputs, targets)
        expected = F.cross_entropy(outputs[task], targets[task])
        self.assertAlmostEqual(logs[task], float(expected.detach()))

    def test_zero_observed_class_weight_avoids_inactive_nonfinite_logits(self):
        outputs, targets = batch()
        task = MULTICLASS_TASKS[0]
        targets[task].zero_()
        with torch.no_grad():
            outputs[task].fill_(float("inf"))
        loss, logs = MultiTaskLoss(class_weights={task: torch.tensor([0., 1., 1., 1., 1.])})(outputs, targets)
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(logs[task], 0.)
        loss.backward()
        torch.testing.assert_close(outputs[task].grad, torch.zeros_like(outputs[task]))
