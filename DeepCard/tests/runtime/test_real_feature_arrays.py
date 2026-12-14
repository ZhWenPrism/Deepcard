import unittest
import numpy as np
from DeepCard.config import FEATURE_ORDER
from DeepCard.feature_engineering import ZScoreScaler
from DeepCard.validation import feature_matrix


class RealFeaturesTests(unittest.TestCase):
    def test_model_inputs_reject_complex_values_before_casting(self):
        x = np.ones((2, len(FEATURE_ORDER)), dtype=complex)
        x[0, 0] += 2j
        with self.assertRaisesRegex(ValueError, "real"):
            feature_matrix(x)

    def test_failed_complex_refit_keeps_the_previous_scaler(self):
        scaler = ZScoreScaler().fit([[1., 2.], [3., 4.]])
        before = scaler.transform([[2., 3.]])
        with self.assertRaisesRegex(ValueError, "real"):
            scaler.fit(np.array([[1 + 2j, 3], [2, 4]]))
        np.testing.assert_array_equal(scaler.transform([[2., 3.]]), before)

    def test_complex_scoring_features_are_not_silently_changed(self):
        scaler = ZScoreScaler().fit([[1., 2.], [3., 4.]])
        with self.assertRaisesRegex(ValueError, "real"):
            scaler.transform(np.array([[2 + 1j, 3]]))

    def test_complex_serialized_statistics_are_rejected(self):
        for field in ("mean_", "std_"):
            with self.subTest(field=field):
                scaler = ZScoreScaler().fit([[1., 2.], [3., 4.]])
                setattr(scaler, field, np.array([1 + 2j, 1]))
                with self.assertRaisesRegex(ValueError, "real"):
                    scaler.transform([[2., 3.]])
