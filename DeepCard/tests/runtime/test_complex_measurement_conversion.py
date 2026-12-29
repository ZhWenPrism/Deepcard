import unittest
import numpy as np
import pandas as pd
from DeepCard.config import FEATURE_ORDER
from DeepCard.cohort_io import order_features
from DeepCard.feature_engineering import add_derived_features


class ComplexMeasurementConversionTest(unittest.TestCase):
    def test_required_features_cannot_drop_imaginary_values(self):
        for value in (1 + 0j, 1 + 2j):
            frame = pd.DataFrame(np.ones((2, 39)), columns=FEATURE_ORDER)
            frame[FEATURE_ORDER[0]] = value
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "real"):
                order_features(frame)

    def test_derived_features_reject_complex_source_columns(self):
        for value in (2 + 0j, 2 + 1j):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "real"):
                add_derived_features(pd.DataFrame({"AV_Vmax": [value]}))

    def test_real_columns_keep_values_and_feature_order(self):
        frame = pd.DataFrame(np.arange(78).reshape(2, 39), columns=FEATURE_ORDER)
        np.testing.assert_array_equal(order_features(frame[FEATURE_ORDER[::-1]]), frame.to_numpy())
        self.assertEqual(add_derived_features(pd.DataFrame({"AV_Vmax": [2]}))["AV_peak_grad"].iloc[0], 16.)
