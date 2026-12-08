
from pathlib import Path
import tempfile
import unittest

from DeepCard.artifacts import checkpoint_paths


class ManifestJsonTest(unittest.TestCase):
    def test_duplicate_fields_cannot_replace_ensemble_membership(self):
        payloads = [
            '{"checkpoints":["deepcard_fold0.pt"],"checkpoints":["deepcard_fold1.pt"]}',
            '{"checkpoints":["deepcard_fold0.pt"],"metadata":{"version":1,"version":2}}',
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "ensemble.json"
            for text in payloads:
                with self.subTest(payload=text):
                    path.write_text(text, encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, "duplicate"):
                        checkpoint_paths(directory)

    def test_non_standard_numeric_constants_cannot_enter_the_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "ensemble.json"
            for value in ("NaN", "Infinity", "-Infinity"):
                path.write_text('{"checkpoints":["deepcard_fold0.pt"],"metadata":'+value+'}', encoding="utf-8")
                with self.subTest(value=value), self.assertRaisesRegex(ValueError, "standard JSON"):
                    checkpoint_paths(directory)

    def test_bom_prefixed_valid_json_preserves_explicit_fold_order(self):
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / "ensemble.json").write_text(
                '{"checkpoints":["deepcard_fold10.pt","deepcard_fold2.pt"]}', encoding="utf-8-sig")
            self.assertEqual([Path(p).name for p in checkpoint_paths(directory)],
                             ["deepcard_fold10.pt", "deepcard_fold2.pt"])
