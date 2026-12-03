import unittest
import torch
from DeepCard.config import BINARY_TASKS, MULTICLASS_TASKS, NUM_SEVERITY
from DeepCard.losses import MultiTaskLoss


class LossWeightOwnershipTest(unittest.TestCase):
    def batch(self):
        gen = torch.Generator().manual_seed(7)
        outputs = {t: torch.randn(2, NUM_SEVERITY, generator=gen) for t in MULTICLASS_TASKS}
        outputs.update({t: torch.randn(2, generator=gen) for t in BINARY_TASKS})
        return outputs, {t: torch.tensor([0, 1]) for t in outputs}

    def test_external_tensor_mutation_cannot_change_an_existing_objective(self):
        outputs, labels = self.batch()
        class_weight, pos_weight = torch.arange(1., 6.), torch.tensor([2.])
        criterion = MultiTaskLoss(class_weights={MULTICLASS_TASKS[0]: class_weight},
                                  pos_weights={BINARY_TASKS[0]: pos_weight})
        expected, logs = criterion(outputs, labels)
        class_weight.fill_(float("nan"))
        pos_weight.fill_(float("nan"))
        actual, updated_logs = criterion(outputs, labels)
        self.assertTrue(torch.isfinite(actual))
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        self.assertEqual(logs, updated_logs)

    def test_scalar_weight_dtype_and_explicit_internal_updates_remain_supported(self):
        weight = torch.tensor(2., dtype=torch.float64)
        criterion = MultiTaskLoss(pos_weights={BINARY_TASKS[0]: weight})
        self.assertEqual(criterion.pos_weights[BINARY_TASKS[0]].dtype, torch.float64)
        criterion.pos_weights[BINARY_TASKS[0]].fill_(3.)
        self.assertEqual(weight.item(), 2.)
        self.assertEqual(criterion.pos_weights[BINARY_TASKS[0]].item(), 3.)
