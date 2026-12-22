"""Checkpoint membership for saved DeepCard ensembles."""
from contextlib import ExitStack
import glob
import json
import os
import pickle
import re
import shutil
import tempfile


def _checkpoint_names(names):
    if (not isinstance(names, (list, tuple)) or not names
            or any(not isinstance(name, str) or re.fullmatch(r"deepcard_fold[0-9]+\.pt", name) is None for name in names)
            or len(set(names)) != len(names)):
        raise ValueError("ensemble.json must list unique fold checkpoint filenames")
    return list(names)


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


def _manifest_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("ensemble.json contains a duplicate field")
        result[key] = value
    return result


def _invalid_manifest_constant(value):
    raise ValueError("ensemble.json must contain standard JSON values")


def checkpoint_paths(directory):
    manifest = os.path.join(directory, "ensemble.json")
    if not os.path.isfile(manifest):
        return sorted(path for path in glob.glob(os.path.join(directory, "deepcard_fold*.pt"))
                      if os.path.isfile(path) and re.fullmatch(r"deepcard_fold[0-9]+\.pt", os.path.basename(path)))
    with open(manifest, encoding="utf-8-sig") as handle:
        data = json.load(handle, object_pairs_hook=_manifest_object, parse_constant=_invalid_manifest_constant)
    names = data.get("checkpoints") if isinstance(data, dict) else None
    return [os.path.join(directory, name) for name in _checkpoint_names(names)]


def write_checkpoint_manifest(directory, names):
    names = _checkpoint_names(names)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=directory,
                                         prefix=".ensemble.", suffix=".tmp", delete=False) as handle:
            temporary = handle.name
            json.dump({"checkpoints": names}, handle)
            handle.write("\n")
        os.replace(temporary, os.path.join(directory, "ensemble.json"))
    finally:
        if temporary is not None and os.path.exists(temporary):
            os.unlink(temporary)
