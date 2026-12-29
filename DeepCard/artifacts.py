"""Checkpoint membership for saved DeepCard ensembles."""
from contextlib import ExitStack
import json
import os
import pickle
import shutil
import tempfile


def load_scaler(path):
    if __package__:
        from .scaling import ZScoreScaler
    else:
        from scaling import ZScoreScaler

    class ScalerUnpickler(pickle.Unpickler):
        def find_class(self, module, name):
            if module in {"feature_engineering", "DeepCard.feature_engineering", "scaling", "DeepCard.scaling"} and name == "ZScoreScaler":
                return ZScoreScaler
            return super().find_class(module, name)

    with open(path, "rb") as handle:
        return ScalerUnpickler(handle).load()


def save_ensemble(directory, models, scaler):
    import torch

    models = tuple(models)
    names = _checkpoint_names([f"deepcard_fold{i}.pt" for i in range(len(models))])
    directory = os.fspath(directory)
    staged, backups, published = {}, {}, []
    retain_backups = False
    try:
        with ExitStack() as handles:
            def stage(name):
                handle = handles.enter_context(tempfile.NamedTemporaryFile(
                    mode="w+b", dir=directory, prefix=".artifact.", suffix=".tmp", delete=False))
                staged[name] = handle.name
                return handle

            stage("ensemble.json").write((json.dumps({"checkpoints": names}) + "\n").encode("utf-8"))
            pickle.dump(scaler, stage("scaler.pkl"))
            for model, name in zip(models, names):
                torch.save(model.state_dict(), stage(name))
        order = names + ["scaler.pkl", "ensemble.json"]
        for name in order:
            destination = os.path.join(directory, name)
            if os.path.lexists(destination):
                if os.path.islink(destination) or not os.path.isfile(destination):
                    raise ValueError("ensemble destinations must be regular files")
                with tempfile.NamedTemporaryFile(dir=directory, prefix=".artifact-backup.",
                                                 suffix=".tmp", delete=False) as handle:
                    backups[name] = handle.name
                shutil.copy2(destination, backups[name])
        try:
            for name in order:
                os.replace(staged[name], os.path.join(directory, name))
                published.append(name)
        except BaseException:
            recovery_error = None
            for name in reversed(published):
                try:
                    destination = os.path.join(directory, name)
                    if name in backups:
                        os.replace(backups[name], destination)
                    else:
                        os.unlink(destination)
                except OSError as error:
                    recovery_error = error
                    retain_backups = True
            if recovery_error is not None:
                raise RuntimeError(f"ensemble recovery files retained in {directory}") from recovery_error
            raise
    finally:
        cleanup = list(staged.values()) + ([] if retain_backups else list(backups.values()))
        for path in cleanup:
            if os.path.exists(path):
                os.unlink(path)


if __package__:
    from .ensemble_manifest import _checkpoint_names, checkpoint_paths, write_checkpoint_manifest
else:
    from ensemble_manifest import _checkpoint_names, checkpoint_paths, write_checkpoint_manifest
