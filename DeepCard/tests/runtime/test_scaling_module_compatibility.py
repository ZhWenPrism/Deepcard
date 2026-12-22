from pathlib import Path
import pickle
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from DeepCard import feature_engineering
from DeepCard.artifacts import load_scaler
from DeepCard.feature_engineering import ZScoreScaler


class ScalingModuleCompatibilityTest(unittest.TestCase):
    def test_legacy_scaler_loading_does_not_import_pandas_or_torch(self):
        scaler = ZScoreScaler().fit([[1., 2.], [3., 4.]])
        with patch.object(ZScoreScaler, "__module__", "feature_engineering"), \
                patch.dict(sys.modules, {"feature_engineering": feature_engineering}):
            payload = pickle.dumps(scaler)
        with tempfile.TemporaryDirectory() as directory:
            file = Path(directory) / "scaler.pkl"
            file.write_bytes(payload)
            code = ("import sys; from DeepCard.artifacts import load_scaler; "
                    "s=load_scaler(sys.argv[1]); assert s.mean_.tolist()==[2.,3.]; "
                    "assert 'pandas' not in sys.modules; assert 'torch' not in sys.modules")
            result = subprocess.run([sys.executable, "-B", "-c", code, str(file)],
                                    cwd=Path(__file__).resolve().parents[3], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)

    def test_current_scaler_and_legacy_alias_keep_transform_and_state(self):
        scaler = ZScoreScaler().fit([[1., 2.], [3., 4.]])
        with tempfile.TemporaryDirectory() as directory:
            file = Path(directory) / "scaler.pkl"
            file.write_bytes(pickle.dumps(scaler))
            restored = load_scaler(file)
        np.testing.assert_array_equal(restored.transform([[2., 3.]]), [[0., 0.]])
        np.testing.assert_array_equal(restored.std_, scaler.std_)
