import unittest
import numpy as np
from DeepCard.config import MULTICLASS_TASKS, BINARY_TASKS
from DeepCard.data import EchoDataset
from DeepCard.evaluate import binary_metrics
from DeepCard.losses import compute_class_weights
from DeepCard.validation import label_vector


class ComplexTrainingLabelsTest(unittest.TestCase):
    def test_complex_labels_are_rejected_by_shared_training_and_evaluation_contracts(self):
        values = np.array([0 + 0j, 1 + 0j])
        for call in (lambda: label_vector(values, 2), lambda: compute_class_weights(values, 2),
                     lambda: binary_metrics(values, [.2, .8])):
            with self.subTest(call=call), self.assertRaisesRegex(ValueError, "label"):
                call()
        labels = {task: np.zeros(2) for task in MULTICLASS_TASKS + BINARY_TASKS}
        labels[BINARY_TASKS[0]] = values
        with self.assertRaisesRegex(ValueError, "label"):
            EchoDataset(np.zeros((2, 39)), labels)

    def test_real_integer_encodings_are_unchanged(self):
        for dtype in (np.int8, np.uint64, np.float64, np.bool_):
            np.testing.assert_array_equal(label_vector(np.array([0, 1], dtype=dtype), 2), [0, 1])
