import unittest
import torch
from DeepCard.data import add_gaussian_noise


class GaussianNoiseScaleTest(unittest.TestCase):
    def test_invalid_scales_fail_without_advancing_the_random_state(self):
        x = torch.ones(2, 3)
        for std in (-.1, float("nan"), float("inf"), -float("inf")):
            with self.subTest(std=std):
                state = torch.random.get_rng_state()
                with self.assertRaisesRegex(ValueError, "noise std"):
                    add_gaussian_noise(x, std)
                self.assertTrue(torch.equal(state, torch.random.get_rng_state()))

    def test_valid_noise_preserves_the_seeded_formula_and_gradients(self):
        state = torch.random.get_rng_state()
        try:
            x = torch.ones(2, 3, requires_grad=True)
            torch.manual_seed(19)
            expected = x + torch.randn_like(x) * .2
            torch.manual_seed(19)
            result = add_gaussian_noise(x, .2)
            self.assertTrue(torch.equal(result, expected))
            result.sum().backward()
            self.assertTrue(torch.equal(x.grad, torch.ones_like(x)))
        finally:
            torch.random.set_rng_state(state)
