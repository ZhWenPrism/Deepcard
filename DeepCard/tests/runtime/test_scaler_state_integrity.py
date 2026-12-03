import unittest
import numpy as np
from DeepCard.feature_engineering import ZScoreScaler


class ScalerStateIntegrityTest(unittest.TestCase):
    def test_malformed_saved_statistics_cannot_broadcast_or_produce_invalid_values(self):
        for mean, std in (([0., 0.], [1.]), ([0., 0.], [0., 1.]),
                          ([0., 0.], [-1., 1.]), ([np.nan, 0.], [1., 1.]),
                          ([0., 0.], [np.inf, 1.]), ([[0., 0.]], [[1., 1.]])):
            scaler = ZScoreScaler()
            scaler.mean_, scaler.std_ = np.asarray(mean), np.asarray(std)
            with self.subTest(mean=mean, std=std), self.assertRaisesRegex(ValueError, "scaler statistics"):
                scaler.transform([[1., 2.]])

    def test_overflowing_refit_preserves_previous_usable_statistics(self):
        scaler = ZScoreScaler().fit([[1., 2.], [3., 4.]])
        expected = scaler.transform([[1., 2.]])
        with self.assertRaisesRegex(ValueError, "scaler statistics"):
            scaler.fit([[1e308, 1.], [1e308, 2.]])
        np.testing.assert_array_equal(scaler.transform([[1., 2.]]), expected)

    def test_valid_list_statistics_and_missing_observations_keep_their_values(self):
        scaler = ZScoreScaler()
        scaler.mean_, scaler.std_ = [2., 5.], [1., 2.]
        actual = scaler.transform([[1., 7.], [np.nan, 5.]])
        np.testing.assert_array_equal(actual[0], [-1., 1.])
        self.assertTrue(np.isnan(actual[1, 0]))
        self.assertEqual(actual[1, 1], 0.)
