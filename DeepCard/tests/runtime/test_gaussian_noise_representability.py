import unittest
import torch
from DeepCard.data import add_gaussian_noise


class GaussianNoiseRepresentabilityTest(unittest.TestCase):
    def test_unrepresentable_positive_scales_fail_without_consuming_rng(self):
        for dtype, scale in ((torch.float16, 1e5), (torch.float32, 1e39),
                             (torch.float16, 1e-20), (torch.float32, 1e-50)):
            with self.subTest(dtype=dtype, scale=scale):
                state = torch.random.get_rng_state()
                try:
                    with self.assertRaisesRegex(ValueError, "noise std"):
                        add_gaussian_noise(torch.ones(2, 3, dtype=dtype), scale)
                    self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
                finally:
                    torch.random.set_rng_state(state)

    def test_valid_scales_keep_seeded_outputs_in_each_feature_dtype(self):
        state = torch.random.get_rng_state()
        try:
            for dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
                for scale in (0., .05):
                    x = torch.ones(2, 3, dtype=dtype, requires_grad=True)
                    torch.manual_seed(29)
                    expected = x + torch.randn_like(x) * scale
                    torch.manual_seed(29)
                    actual = add_gaussian_noise(x, scale)
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                    actual.sum().backward()
                    torch.testing.assert_close(x.grad, torch.ones_like(x))
        finally:
            torch.random.set_rng_state(state)
