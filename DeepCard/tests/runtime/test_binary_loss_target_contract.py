import unittest
import torch
from DeepCard.config import MULTICLASS_TASKS, BINARY_TASKS
from DeepCard.losses import MultiTaskLoss


class BinaryLossTargetContractTest(unittest.TestCase):
    def criterion(self):
        task = BINARY_TASKS[0]
        weights = {name: float(name == task) for name in MULTICLASS_TASKS + BINARY_TASKS}
        return task, MultiTaskLoss(task_weights=weights)

    def test_invalid_targets_fail_before_bce_or_loss_precision_conversion(self):
        task, loss = self.criterion()
        for values in ([-1., 1.], [0., 2.], [0., .5], [0., float("nan")],
                       [0., 1. + 1e-12], [0j, 1 + 0j]):
            logits = torch.tensor([-.3, .7], requires_grad=True)
            targets = torch.tensor(values, dtype=torch.complex128 if isinstance(values[0], complex) else torch.float64)
            with self.subTest(values=values), self.assertRaisesRegex(ValueError, "binary targets"):
                loss({task: logits}, {task: targets})
            self.assertIsNone(logits.grad)

    def test_empty_or_misaligned_targets_are_rejected(self):
        task, loss = self.criterion()
        for logits, values in ((torch.zeros(0), torch.zeros(0)), (torch.zeros(2), torch.zeros(2, 1))):
            with self.subTest(shape=values.shape), self.assertRaisesRegex(ValueError, "binary targets"):
                loss({task: logits}, {task: values})

    def test_valid_targets_keep_bce_values_and_gradients(self):
        task, loss = self.criterion()
        for dtype in (torch.int64, torch.bool, torch.float64):
            logits = torch.tensor([-.3, .7], requires_grad=True)
            targets = torch.tensor([0, 1], dtype=dtype)
            actual, _ = loss({task: logits}, {task: targets})
            expected = torch.nn.functional.binary_cross_entropy_with_logits(logits, targets.float())
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            actual.backward()
            self.assertTrue(torch.isfinite(logits.grad).all())
