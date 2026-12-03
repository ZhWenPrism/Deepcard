import io
import unittest
import numpy as np
import pandas as pd

from DeepCard.config import BINARY_TASKS, FEATURE_ORDER, MULTICLASS_TASKS
from DeepCard.data import load_xy


class CSVHeaderDuplicatesTest(unittest.TestCase):
    def frame(self):
        frame = pd.DataFrame({name: [1., 2.] for name in FEATURE_ORDER})
        for name in MULTICLASS_TASKS + BINARY_TASKS:
            frame[name] = [0, 1]
        return frame

    def test_duplicate_feature_or_label_headers_are_rejected_before_mangling(self):
        frame = self.frame()
        for name in (FEATURE_ORDER[0], BINARY_TASKS[0]):
            duplicate = pd.concat([frame, frame[[name]]], axis=1)
            for source in (io.StringIO(duplicate.to_csv(index=False)),
                           io.BytesIO(duplicate.to_csv(index=False).encode("utf-8-sig"))):
                with self.subTest(name=name, source=type(source).__name__):
                    with self.assertRaisesRegex(ValueError, "Duplicate CSV columns"):
                        load_xy(source)

    def test_seekable_text_and_bom_binary_inputs_preserve_valid_rows_and_labels(self):
        frame = self.frame()
        expected = load_xy(io.StringIO(frame.to_csv(index=False)))
        actual = load_xy(io.BytesIO(frame.to_csv(index=False).encode("utf-8-sig")))
        np.testing.assert_array_equal(actual[0], expected[0])
        for task in expected[1]:
            np.testing.assert_array_equal(actual[1][task], expected[1][task])
