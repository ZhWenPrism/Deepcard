import unittest
import torch

from DeepCard.train import _train_epoch


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(1.))

    def forward(self, x):
        return self.weight * x, None


class FiniteTrainingUpdates(unittest.TestCase):
    def test_bad_updates_preserve_parameters_and_optimizer_state(self):
        for fault in ("loss", "gradient"):
            with self.subTest(fault=fault):
                model = Model()
                optimizer = torch.optim.Adam(model.parameters())
                def criterion(out, targets):
                    return out.sum() * (float("nan") if fault == "loss" else 1.), {}
                if fault == "gradient":
                    model.weight.register_hook(lambda grad: grad * float("inf"))
                with self.assertRaisesRegex(ValueError, "finite"):
                    _train_epoch(model, [(torch.ones(2), {})], criterion, optimizer, "cpu", 0.)
                self.assertEqual(model.weight.item(), 1.)
                self.assertFalse(optimizer.state)

    def test_finite_training_still_updates_parameters(self):
        model = Model()
        optimizer = torch.optim.Adam(model.parameters())
        _train_epoch(model, [(torch.ones(2), {})], lambda out, y: (out.sum(), {}),
                     optimizer, "cpu", 0.)
        self.assertLess(model.weight.item(), 1.)


if __name__ == "__main__":
    unittest.main()
