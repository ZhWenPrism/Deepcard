import types
import unittest
from unittest.mock import patch
import numpy as np
import torch
from DeepCard.interpret import shap_global_importance


class Model(torch.nn.Module):
    def forward(self, x):
        return {"task": x.sum(dim=1)}, None


class ShapRealContributionsTest(unittest.TestCase):
    def importance(self, contributions):
        class Explainer:
            def __init__(self, *args):
                pass
            def shap_values(self, *args):
                return contributions
        with patch.dict("sys.modules", {"shap": types.SimpleNamespace(GradientExplainer=Explainer)}):
            return shap_global_importance(Model(), np.zeros((2, 39)), np.ones((2, 39)), "task")

    def test_complex_arrays_and_legacy_lists_are_not_reported_as_real_importance(self):
        for contributions in (np.ones((2, 39), complex), np.full((2, 39, 1), 1 + 2j),
                              [np.full((2, 39), 1 + 1j)]):
            with self.subTest(type=type(contributions)), self.assertRaisesRegex(ValueError, "real contributions"):
                self.importance(contributions)

    def test_signed_real_outputs_keep_existing_global_importance(self):
        values = [np.ones((2, 39)), np.full((2, 39), -3.)]
        np.testing.assert_array_equal(list(self.importance(values).values()), np.full(39, 2.))
