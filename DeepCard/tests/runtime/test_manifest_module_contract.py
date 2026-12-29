import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from DeepCard import artifacts


class ManifestModuleContractTest(unittest.TestCase):
    def test_membership_roundtrip_preserves_order_and_user_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "notes.txt").write_text("notes")
            names = ["deepcard_fold2.pt", "deepcard_fold0.pt"]
            artifacts.write_checkpoint_manifest(root, names)
            self.assertEqual(artifacts.checkpoint_paths(root), [str(root / name) for name in names])
            self.assertEqual(json.loads((root / "ensemble.json").read_text()), {"checkpoints": names})
            self.assertEqual((root / "notes.txt").read_text(), "notes")
            self.assertEqual({p.name for p in root.iterdir()}, {"notes.txt", "ensemble.json"})
        if importlib.util.find_spec("DeepCard.ensemble_manifest"):
            from DeepCard import ensemble_manifest
            self.assertIs(artifacts.checkpoint_paths, ensemble_manifest.checkpoint_paths)
            self.assertIs(artifacts.write_checkpoint_manifest, ensemble_manifest.write_checkpoint_manifest)

    def test_manifest_reader_imports_without_model_or_array_dependencies(self):
        if not importlib.util.find_spec("DeepCard.ensemble_manifest"):
            self.skipTest("manifest module has not been extracted")
        code = ("import sys; sys.modules['torch']=None; sys.modules['numpy']=None; "
                "from DeepCard.ensemble_manifest import checkpoint_paths; "
                "assert 'DeepCard.artifacts' not in sys.modules")
        result = subprocess.run([sys.executable, "-B", "-c", code], cwd=Path(__file__).resolve().parents[3], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
