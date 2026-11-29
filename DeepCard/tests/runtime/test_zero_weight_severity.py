import unittest
import torch
from DeepCard.config import MULTICLASS_TASKS, BINARY_TASKS, NUM_SEVERITY
from DeepCard.losses import MultiTaskLoss


class ZeroWeightSeverityTest(unittest.TestCase):
    def batch(self):
        outputs = {t: torch.zeros(3, NUM_SEVERITY, requires_grad=True) for t in MULTICLASS_TASKS}
        outputs.update({t: torch.zeros(3, requires_grad=True) for t in BINARY_TASKS})
        targets = {t: torch.zeros(3, dtype=torch.long) for t in outputs}
        return outputs, targets

    def test_zero_observed_weights_contribute_zero_and_keep_gradients_finite(self):
        outputs, targets = self.batch()
        task = MULTICLASS_TASKS[0]
        criterion = MultiTaskLoss(class_weights={task: torch.tensor([0., 1., 1., 1., 1.])})
        loss, logs = criterion(outputs, targets)
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(logs[task], 0.)
        loss.backward()
        for output in outputs.values():
            self.assertTrue(torch.isfinite(output.grad).all())
        self.assertEqual(float(outputs[task].grad.abs().sum()), 0.)

    def test_positive_observed_weights_keep_cross_entropy_normalization(self):
        outputs, targets = self.batch()
        task = MULTICLASS_TASKS[0]
        targets[task] = torch.tensor([0, 1, 1])
        weights = torch.tensor([1., 2., 3., 4., 5.])
        _, logs = MultiTaskLoss(class_weights={task: weights})(outputs, targets)
        expected = torch.nn.functional.cross_entropy(outputs[task], targets[task], weight=weights)
        self.assertAlmostEqual(logs[task], float(expected.detach()), places=6)
