import importlib.util
import unittest
import numpy as np
import torch
from DeepCard import train
from DeepCard.config import MULTICLASS_TASKS, BINARY_TASKS, NUM_SEVERITY


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(.5))
    def forward(self, x):
        return self.weight * x, None


class OptimizationModuleContractTest(unittest.TestCase):
    def test_training_step_retains_the_same_sgd_update_and_noise_rng(self):
        state = torch.random.get_rng_state()
        try:
            model = Model()
            optimizer = torch.optim.SGD(model.parameters(), lr=.1)
            features = torch.tensor([1., 2.])
            torch.manual_seed(31)
            expected_batch = features + torch.randn_like(features) * .05
            expected_state = torch.random.get_rng_state()
            reference = Model()
            reference_optimizer = torch.optim.SGD(reference.parameters(), lr=.1)
            (reference.weight * expected_batch).sum().backward()
            reference_optimizer.step()
            expected = reference.weight.detach()
            torch.manual_seed(31)
            train._train_epoch(model, [(features, {})], lambda output, targets: (output.sum(), {}), optimizer, "cpu", .05)
            torch.testing.assert_close(model.weight, expected, rtol=0, atol=0)
            self.assertTrue(torch.equal(torch.random.get_rng_state(), expected_state))
        finally:
            torch.random.set_rng_state(state)
        if importlib.util.find_spec("DeepCard.optimization"):
            from DeepCard import optimization
            self.assertIs(train._make_loss, optimization._make_loss)
            self.assertIs(train._train_epoch, optimization._train_epoch)

    def test_fold_local_weights_preserve_class_and_positive_support(self):
        labels = {task: np.array([0, 0, 1]) for task in MULTICLASS_TASKS + BINARY_TASKS}
        loss = train._make_loss(labels)
        for task in MULTICLASS_TASKS:
            counts = np.array([2., 1.] + [1.] * (NUM_SEVERITY - 2))
            np.testing.assert_allclose(loss.class_weights[task], counts.sum() / (NUM_SEVERITY * counts))
        for task in BINARY_TASKS:
            torch.testing.assert_close(loss.pos_weights[task], torch.tensor([2.]))
