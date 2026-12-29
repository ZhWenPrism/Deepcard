import importlib.util
from pathlib import Path
import pickle
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from DeepCard import artifacts, feature_engineering, scaling
from DeepCard.scaling import ZScoreScaler


class ScalerIOContractTest(unittest.TestCase):
    def test_package_and_legacy_pickle_names_restore_the_fitted_transform(self):
        data = np.arange(117, dtype=float).reshape(3, 39)
        scaler = ZScoreScaler().fit(data)
        expected = scaler.transform(data)
        loaders = [artifacts.load_scaler]
        if importlib.util.find_spec("DeepCard.scaler_io"):
            from DeepCard.scaler_io import load_scaler
            self.assertIs(artifacts.load_scaler, load_scaler)
            loaders.append(load_scaler)
        for module, source in (("feature_engineering", feature_engineering), ("DeepCard.feature_engineering", feature_engineering),
                               ("scaling", scaling), ("DeepCard.scaling", scaling)):
            with self.subTest(module=module), tempfile.TemporaryDirectory() as directory:
                with patch.object(ZScoreScaler, "__module__", module), patch.dict(sys.modules, {module: source}):
                    payload = pickle.dumps(scaler)
                path = Path(directory) / "scaler.pkl"
                path.write_bytes(payload)
                for loader in loaders:
                    restored = loader(path)
                    self.assertIs(type(restored), ZScoreScaler)
                    np.testing.assert_array_equal(restored.transform(data), expected)

    def test_invalid_scaler_state_still_fails_at_transform(self):
        scaler = ZScoreScaler()
        scaler.mean_ = np.zeros(39)
        scaler.std_ = np.zeros(39)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "scaler.pkl"
            path.write_bytes(pickle.dumps(scaler))
            restored = artifacts.load_scaler(path)
            with self.assertRaisesRegex(ValueError, "positive scales"):
                restored.transform(np.zeros((1, 39)))
