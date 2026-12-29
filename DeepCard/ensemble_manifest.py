"""Fold membership and manifest publication for saved ensembles."""
import glob
import json
import os
import re
import tempfile


def _checkpoint_names(names):
    if (not isinstance(names, (list, tuple)) or not names
            or any(not isinstance(name, str) or re.fullmatch(r"deepcard_fold[0-9]+\.pt", name) is None for name in names)
            or len(set(names)) != len(names)):
        raise ValueError("ensemble.json must list unique fold checkpoint filenames")
    return list(names)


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
