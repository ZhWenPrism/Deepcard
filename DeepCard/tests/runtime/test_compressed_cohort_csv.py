
import io
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from DeepCard.config import FEATURE_ORDER, MULTICLASS_TASKS, BINARY_TASKS
from DeepCard.data import load_xy


def cohort():
    frame = pd.DataFrame({name: [1., 2.] for name in FEATURE_ORDER})
    for task in MULTICLASS_TASKS + BINARY_TASKS:
        frame[task] = [0, 1]
    return frame


class CompressedCohortTest(unittest.TestCase):
    def test_compressed_paths_match_plain_csv_features_and_labels(self):
        frame = cohort()
        expected_x, expected_y = load_xy(io.StringIO(frame.to_csv(index=False)))
        with tempfile.TemporaryDirectory() as directory:
            for suffix in (".csv.gz", ".csv.bz2", ".csv.xz", ".zip"):
                with self.subTest(suffix=suffix):
                    path = Path(directory) / ("cohort" + suffix)
                    frame.to_csv(path, index=False)
                    actual_x, actual_y = load_xy(path)
                    np.testing.assert_array_equal(actual_x, expected_x)
                    for task in expected_y:
                        np.testing.assert_array_equal(actual_y[task], expected_y[task])

    def test_compressed_headers_still_reject_duplicate_columns(self):
        frame = cohort()
        frame.insert(0, FEATURE_ORDER[0], frame[FEATURE_ORDER[0]], allow_duplicates=True)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "duplicate.csv.gz"
            frame.to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "Duplicate CSV columns"):
                load_xy(path)
