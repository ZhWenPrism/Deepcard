import unittest
import numpy as np
import torch
from DeepCard.config import MULTICLASS_TASKS, BINARY_TASKS, NUM_SEVERITY
from DeepCard.train import ensemble_predict


class OutputModel(torch.nn.Module):
    def __init__(self, task=None, fault=None):
        super().__init__()
        self.task, self.fault = task, fault

    def forward(self, x):
        outputs = {t: torch.zeros(len(x), NUM_SEVERITY) for t in MULTICLASS_TASKS}
        outputs.update({t: torch.zeros(len(x)) for t in BINARY_TASKS})
        if self.fault == "missing":
            del outputs[self.task]
        elif self.fault == "batch":
            outputs[self.task] = outputs[self.task][:1]
        elif self.fault in ("nan", "inf"):
            outputs[self.task].fill_(float(self.fault))
        return outputs, None


class EnsembleOutputContractTest(unittest.TestCase):
    def test_invalid_task_outputs_cannot_broadcast_or_produce_nonfinite_predictions(self):
        features = np.ones((3, 39), dtype=np.float32)
        for task in (MULTICLASS_TASKS[0], BINARY_TASKS[0]):
            for fault in ("missing", "batch", "nan", "inf"):
                with self.subTest(task=task, fault=fault), self.assertRaisesRegex(ValueError, "ensemble logits"):
                    ensemble_predict([OutputModel(task, fault)], features)

    def test_valid_outputs_keep_all_task_shapes_and_probabilities(self):
        result = ensemble_predict([OutputModel()], np.ones((3, 39)), batch_size=2)
        for task in MULTICLASS_TASKS:
            np.testing.assert_allclose(result[task], np.full((3, 5), .2), atol=1e-7)
        for task in BINARY_TASKS:
            np.testing.assert_allclose(result[task], np.full(3, .5), atol=1e-7)
