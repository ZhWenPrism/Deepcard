import unittest
import warnings

import numpy as np

from DeepCard.evaluate import binary_metrics, bootstrap_ci, multiclass_accuracy


class EvaluationRealProbabilitiesTest(unittest.TestCase):
    def test_complex_binary_and_bootstrap_scores_are_rejected_without_casting(self):
        probabilities = np.array([.2 + .3j, .8 + 0j])
        for evaluate in (binary_metrics, lambda y, p: bootstrap_ci(y, p, n=2)):
            with self.subTest(evaluate=evaluate), warnings.catch_warnings(record=True) as emitted:
                with self.assertRaisesRegex(ValueError, "real"):
                    evaluate([0, 1], probabilities)
                self.assertFalse(emitted)

    def test_complex_severity_probabilities_are_rejected_without_casting(self):
        probabilities = np.full((2, 5), .2 + .1j)
        with warnings.catch_warnings(record=True) as emitted:
            with self.assertRaisesRegex(ValueError, "real"):
                multiclass_accuracy([0, 1], probabilities)
            self.assertFalse(emitted)

    def test_real_probabilities_retain_metrics(self):
        metrics = binary_metrics([0, 1], [.2, .8])
        self.assertEqual(metrics["auc"], 1.)
        self.assertEqual(metrics["accuracy"], 1.)
        self.assertEqual(multiclass_accuracy([0, 1], np.eye(5)[[0, 1]]), 1.)
