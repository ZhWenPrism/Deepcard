import unittest
from unittest.mock import patch
import weakref
import numpy as np
import torch
from DeepCard.config import MULTICLASS_TASKS, BINARY_TASKS, NUM_SEVERITY
from DeepCard.train import ensemble_predict


class ConstantModel(torch.nn.Module):
    def __init__(self, scale):
        super().__init__()
        self.scale = scale

    def forward(self, x):
        logits = torch.arange(NUM_SEVERITY, dtype=x.dtype).expand(len(x), -1) * self.scale
        outputs = {t: logits for t in MULTICLASS_TASKS}
        outputs.update({t: torch.full((len(x),), self.scale, dtype=x.dtype) for t in BINARY_TASKS})
        return outputs, None


class EnsembleProbabilityBuffersTest(unittest.TestCase):
    def test_probability_arrays_do_not_accumulate_with_the_number_of_models(self):
        models = [ConstantModel((i - 3) / 10) for i in range(12)]
        references, peak = [], [0]
        original = torch.Tensor.numpy
        def tracked(tensor, *args, **kwargs):
            array = original(tensor, *args, **kwargs)
            references.append(weakref.ref(array))
            peak[0] = max(peak[0], sum(ref() is not None for ref in references))
            return array
        with patch.object(torch.Tensor, "numpy", tracked):
            result = ensemble_predict(models, np.ones((5, 39), np.float32), batch_size=2)
        self.assertLessEqual(peak[0], 2 * (len(MULTICLASS_TASKS) + len(BINARY_TASKS)))
        expected_class = np.mean([torch.softmax(torch.arange(5) * m.scale, dim=0).numpy() for m in models], axis=0)
        expected_binary = np.mean([torch.sigmoid(torch.tensor(m.scale)).item() for m in models])
        for task in MULTICLASS_TASKS:
            np.testing.assert_allclose(result[task], np.broadcast_to(expected_class, (5, 5)), rtol=1e-6)
        for task in BINARY_TASKS:
            np.testing.assert_allclose(result[task], expected_binary, rtol=1e-6)
