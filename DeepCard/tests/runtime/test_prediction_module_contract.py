import importlib.util
import subprocess
import sys
import unittest
from pathlib import Path
import numpy as np
import torch
from DeepCard import train
from DeepCard.config import MULTICLASS_TASKS, BINARY_TASKS, NUM_SEVERITY


class Model(torch.nn.Module):
    def forward(self, x):
        values = {task: x[:, :NUM_SEVERITY] for task in MULTICLASS_TASKS}
        values.update({task: x[:, 0] for task in BINARY_TASKS})
        return values, None


class PredictionModuleContractTest(unittest.TestCase):
    def test_generator_members_and_partial_batches_keep_task_probabilities(self):
        features = np.arange(195, dtype=np.float32).reshape(5, 39) / 195
        actual = train.ensemble_predict((Model() for _ in range(2)), features, batch_size=2)
        multiclass = torch.softmax(torch.from_numpy(features[:, :5]), dim=1).numpy()
        binary = torch.sigmoid(torch.from_numpy(features[:, 0])).numpy()
        for task in MULTICLASS_TASKS:
            np.testing.assert_array_equal(actual[task], multiclass)
        for task in BINARY_TASKS:
            np.testing.assert_array_equal(actual[task], binary)
        if importlib.util.find_spec("DeepCard.prediction"):
            from DeepCard.prediction import ensemble_predict
            self.assertIs(train.ensemble_predict, ensemble_predict)

    def test_inference_import_does_not_require_sklearn_or_training_modules(self):
        if not importlib.util.find_spec("DeepCard.prediction"):
            self.skipTest("prediction module has not been extracted")
        code = ("import sys; sys.modules['sklearn']=None; "
                "from DeepCard.prediction import ensemble_predict; "
                "assert 'DeepCard.train' not in sys.modules; "
                "assert 'DeepCard.data' not in sys.modules; "
                "assert 'DeepCard.losses' not in sys.modules")
        result = subprocess.run([sys.executable, "-B", "-c", code], cwd=Path(__file__).resolve().parents[3], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
