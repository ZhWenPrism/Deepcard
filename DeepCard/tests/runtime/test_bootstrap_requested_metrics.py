import unittest
from unittest.mock import patch

import numpy as np

from DeepCard import evaluate


class RequestedMetricBootstrapTests(unittest.TestCase):
    def test_seeded_intervals_keep_existing_metric_definitions(self):
        for truth, probabilities in (
            ([0, 0, 1, 1, 1, 0], [0.1, 0.5, 0.5, 0.8, 0.2, 0.9]),
            ([1, 1, 1], [0.1, 0.5, 0.9]),
        ):
            truth, probabilities = np.array(truth), np.array(probabilities)
            for metric in ("sensitivity", "specificity", "precision", "f1", "accuracy"):
                with self.subTest(metric=metric, truth=truth.tolist()):
                    rng = np.random.default_rng(17)
                    values = []
                    for _ in range(35):
                        indices = rng.integers(0, len(truth), len(truth))
                        values.append(evaluate.binary_metrics(
                            truth[indices], probabilities[indices])[metric])
                    expected = np.percentile(values, [2.5, 97.5])
                    np.testing.assert_array_equal(
                        evaluate.bootstrap_ci(truth, probabilities, metric, n=35, seed=17),
                        expected)

    def test_accuracy_resamples_do_not_rank_probabilities(self):
        with patch.object(evaluate, "roc_auc_score", wraps=evaluate.roc_auc_score) as auc:
            evaluate.bootstrap_ci([0, 1] * 10, [0.2, 0.8] * 10,
                                  "accuracy", n=40, seed=3)
        self.assertEqual(auc.call_count, 1)


if __name__ == "__main__":
    unittest.main()
