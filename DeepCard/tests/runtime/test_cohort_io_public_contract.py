import gzip
import io
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from DeepCard.config import BINARY_TASKS, FEATURE_ORDER, MULTICLASS_TASKS
from DeepCard.data import load_xy, order_features


class CohortIOPublicContractTest(unittest.TestCase):
    def frame(self):
        frame = pd.DataFrame({name: [1., 2.] for name in FEATURE_ORDER})
        for name in MULTICLASS_TASKS + BINARY_TASKS:
            frame[name] = [0, 1]
        return frame

    def test_compressed_and_stream_inputs_keep_feature_and_task_alignment(self):
        text = self.frame().to_csv(index=False)
        expected = load_xy(io.StringIO(text))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cohort.csv.gz"
            path.write_bytes(gzip.compress(text.encode("utf-8")))
            actual = load_xy(path)
        np.testing.assert_array_equal(actual[0], expected[0])
        self.assertEqual(actual[0].shape, (2, len(FEATURE_ORDER)))
        self.assertEqual(tuple(actual[1]), tuple(MULTICLASS_TASKS + BINARY_TASKS))
        for task in actual[1]:
            np.testing.assert_array_equal(actual[1][task], [0, 1])

    def test_duplicate_headers_still_fail_before_column_mangling(self):
        text = self.frame().to_csv(index=False)
        lines = text.splitlines()
        duplicate = FEATURE_ORDER[0]
        modified = lines[0] + "," + duplicate + "\n" + "\n".join(line + ",1" for line in lines[1:])
        with self.assertRaisesRegex(ValueError, "Duplicate CSV columns"):
            load_xy(io.StringIO(modified))

    def test_order_features_preserves_the_published_order(self):
        frame = self.frame().loc[:, list(reversed(FEATURE_ORDER))]
        np.testing.assert_array_equal(order_features(frame), np.array([[1.] * 39, [2.] * 39]))


    def test_derived_feature_alias_remains_available_from_data(self):
        from DeepCard import data, feature_engineering
        self.assertIs(data.add_derived_features, feature_engineering.add_derived_features)
