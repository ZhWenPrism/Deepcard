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


class DisabledLossBranchesTest(unittest.TestCase):
    def test_disabled_nonfinite_outputs_do_not_poison_active_tasks(self):
        outputs, targets = batch()
        disabled = (MULTICLASS_TASKS[0], BINARY_TASKS[0])
        for task in disabled:
            with torch.no_grad():
                outputs[task].fill_(float("nan"))
        objective = MultiTaskLoss(task_weights={t: 0 for t in disabled})
        loss, logs = objective(outputs, targets)
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(all(logs[t] == 0 for t in disabled))
        loss.backward()
        for task, output in outputs.items():
            if task in disabled:
                self.assertTrue(output.grad is None or not output.grad.any())
            else:
                self.assertTrue(torch.isfinite(output.grad).all())

    def test_disabled_tasks_do_not_require_outputs_or_targets(self):
        active = BINARY_TASKS[0]
        weights = {t: float(t == active) for t in MULTICLASS_TASKS + BINARY_TASKS}
        output = torch.zeros(2, requires_grad=True)
        loss, logs = MultiTaskLoss(task_weights=weights)(
            {active: output}, {active: torch.tensor([0., 1.])})
        self.assertAlmostEqual(float(loss.detach()), float(F.binary_cross_entropy_with_logits(
            output, torch.tensor([0., 1.]))))
        self.assertEqual(set(logs), set(weights))
        loss.backward()
        self.assertTrue(torch.isfinite(output.grad).all())
