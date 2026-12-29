import unittest
import numpy as np
from DeepCard.scaling import ZScoreScaler


class ScalerTransformOverflowTest(unittest.TestCase):
    def test_finite_inputs_cannot_silently_become_infinite(self):
        for mean, std, value in ((1e308, 1., -1e308), (0., 1e-308, 1e308)):
            scaler = ZScoreScaler()
            scaler.mean_ = np.array([mean])
            scaler.std_ = np.array([std])
            with self.subTest(mean=mean, std=std), self.assertRaisesRegex(ValueError, "standardized"):
                scaler.transform([[value]])
            np.testing.assert_array_equal(scaler.mean_, [mean])
            np.testing.assert_array_equal(scaler.std_, [std])

    def test_missing_values_and_empty_batches_keep_existing_behavior(self):
        scaler = ZScoreScaler().fit([[1., 4.], [3., 4.]])
        result = scaler.transform([[np.nan, 4.], [2., 5.]])
        np.testing.assert_allclose(result, [[np.nan, 0.], [0., 1.]], equal_nan=True)
        self.assertEqual(scaler.transform(np.empty((0, 2))).shape, (0, 2))
