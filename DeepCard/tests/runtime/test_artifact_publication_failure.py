
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from DeepCard.artifacts import save_ensemble


class ArtifactPublicationTest(unittest.TestCase):
    def test_late_replacement_failure_restores_old_members_and_keeps_unrelated_files(self):
        for failed_name in ("deepcard_fold1.pt", "scaler.pkl", "ensemble.json"):
            with self.subTest(failed_name=failed_name), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                originals = {"deepcard_fold0.pt": b"previous fold", "scaler.pkl": b"previous scaler",
                             "ensemble.json": json.dumps({"checkpoints": ["deepcard_fold0.pt"]}).encode(),
                             "notes.txt": b"user notes"}
                for name, content in originals.items():
                    (root / name).write_bytes(content)
                replace = os.replace
                triggered = False

                def fail_once(source, destination):
                    nonlocal triggered
                    if Path(destination).name == failed_name and not triggered:
                        triggered = True
                        raise OSError("synthetic publication failure")
                    return replace(source, destination)

                with patch("DeepCard.artifacts.os.replace", side_effect=fail_once):
                    with self.assertRaisesRegex(OSError, "synthetic publication"):
                        save_ensemble(root, [torch.nn.Linear(1, 1), torch.nn.Linear(1, 1)], {"scale": 1})
                self.assertTrue(triggered)
                self.assertEqual({p.name: p.read_bytes() for p in root.iterdir()}, originals)

    def test_success_publishes_membership_last_and_keeps_unlisted_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "notes.txt").write_text("user notes", encoding="utf-8")
            save_ensemble(root, [torch.nn.Linear(1, 1)], {"scale": 1})
            self.assertEqual(json.loads((root / "ensemble.json").read_text())["checkpoints"], ["deepcard_fold0.pt"])
            self.assertEqual((root / "notes.txt").read_text(), "user notes")
            self.assertEqual({p.name for p in root.iterdir()},
                             {"deepcard_fold0.pt", "scaler.pkl", "ensemble.json", "notes.txt"})

    def test_failed_rollback_keeps_the_original_bytes_recoverable(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            originals = {"deepcard_fold0.pt": b"previous fold", "scaler.pkl": b"previous scaler",
                         "ensemble.json": b'{"checkpoints":["deepcard_fold0.pt"]}'}
            for name, content in originals.items():
                (root / name).write_bytes(content)
            replace = os.replace

            def fail(source, destination):
                if Path(destination).name in {"scaler.pkl", "deepcard_fold0.pt"}:
                    if Path(destination).name == "scaler.pkl" or ".artifact-backup." in str(source):
                        raise OSError("synthetic permanent failure")
                return replace(source, destination)

            with patch("DeepCard.artifacts.os.replace", side_effect=fail):
                with self.assertRaisesRegex(RuntimeError, "recovery files"):
                    save_ensemble(root, [torch.nn.Linear(1, 1)], {"scale": 1})
            remaining = {p.read_bytes() for p in root.iterdir()}
            self.assertTrue(set(originals.values()).issubset(remaining))
