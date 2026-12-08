import unittest

import numpy as np
import torch

from DeepCard.config import BINARY_TASKS, FEATURE_ORDER, MULTICLASS_TASKS, NUM_SEVERITY
from DeepCard.evaluate import multiclass_accuracy
from DeepCard.train import ensemble_predict


class FixedModel(torch.nn.Module):
    def __init__(self, dtype, offset):
        super().__init__()
        self.dtype = dtype
        self.offset = offset

    def forward(self, batch):
        values = torch.tensor([-1.7, 0.2, 1.1, -0.3, 0.8],
                              dtype=self.dtype, device=batch.device)
        values = values + self.offset
        outputs = {task: values.expand(len(batch), NUM_SEVERITY)
                   for task in MULTICLASS_TASKS}
        outputs.update({task: values[0].expand(len(batch)) for task in BINARY_TASKS})
        return outputs, None


class LowPrecisionEnsembleTests(unittest.TestCase):
    def test_supported_dtypes_keep_normalised_probabilities_across_batches(self):
        features = np.zeros((5, len(FEATURE_ORDER)), dtype=np.float32)
        for dtype in (torch.bfloat16, torch.float16, torch.float32, torch.float64):
            with self.subTest(dtype=dtype):
                models = [FixedModel(dtype, offset) for offset in (0.0, 0.3)]
                expected = {task: [] for task in MULTICLASS_TASKS + BINARY_TASKS}
                for model in models:
                    outputs, _ = model(torch.from_numpy(features))
                    for task, logits in outputs.items():
                        if dtype in (torch.float16, torch.bfloat16):
                            logits = logits.float()
                        values = (torch.softmax(logits, dim=1) if task in MULTICLASS_TASKS
                                  else torch.sigmoid(logits))
                        expected[task].append(values.numpy().astype(np.float32))
                result = ensemble_predict(models, features, batch_size=2)
                for task, values in result.items():
                    self.assertEqual(values.dtype, np.float32)
                    np.testing.assert_allclose(
                        values, np.mean(expected[task], axis=0), rtol=0, atol=1e-7)
                for task in MULTICLASS_TASKS:
                    np.testing.assert_allclose(result[task].sum(axis=1), 1, rtol=0, atol=1e-6)
                    self.assertTrue(np.isfinite(multiclass_accuracy([0] * len(features), result[task])))


if __name__ == "__main__":
    unittest.main()
