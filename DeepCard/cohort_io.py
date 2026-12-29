"""Labeled cohort CSV parsing and fixed feature-column ordering."""
import csv
from collections import Counter

import numpy as np
import pandas as pd
from pandas.io.common import get_handle

if __package__:
    from .config import FEATURE_ORDER, MULTICLASS_TASKS, BINARY_TASKS
    from .feature_engineering import add_derived_features
    from .validation import training_labels
else:
    from config import FEATURE_ORDER, MULTICLASS_TASKS, BINARY_TASKS
    from feature_engineering import add_derived_features
    from validation import training_labels


def order_features(df: pd.DataFrame) -> np.ndarray:
    """Return the feature matrix arranged in the fixed clinical 1-D order."""
    missing = [f for f in FEATURE_ORDER if f not in df.columns]
    if missing:
        raise ValueError(f"Missing required features: {missing}")
    duplicates = df.columns[df.columns.duplicated()]
    duplicates = [f for f in FEATURE_ORDER if f in duplicates]
    if duplicates:
        raise ValueError(f"Duplicate required features: {duplicates}")
    selected = df[FEATURE_ORDER].to_numpy()
    if np.iscomplexobj(selected):
        raise ValueError("measurements must contain real values")
    return df[FEATURE_ORDER].to_numpy(dtype=float)


def load_xy(csv_path):
    """Load a labeled cohort CSV for the training and evaluation entry points."""
    def read_header(handle):
        lines = (line.decode("utf-8") if isinstance(line, bytes) else line for line in handle)
        header = next(csv.reader(lines), [])
        if header:
            header[0] = header[0].removeprefix("\ufeff")
        return header

    if hasattr(csv_path, "read"):
        position = csv_path.tell()
        try:
            header = read_header(csv_path)
        finally:
            csv_path.seek(position)
    else:
        with get_handle(csv_path, "r", encoding="utf-8-sig", compression="infer") as handles:
            header = read_header(handles.handle)
    duplicates = [name for name, count in Counter(header).items() if count > 1]
    if duplicates:
        raise ValueError(f"Duplicate CSV columns: {duplicates}")
    frame = add_derived_features(pd.read_csv(csv_path))
    tasks = MULTICLASS_TASKS + BINARY_TASKS
    missing = [task for task in tasks if task not in frame.columns]
    if missing:
        raise ValueError(f"Missing task labels: {missing}")
    features = order_features(frame)
    labels = training_labels({task: frame[task].to_numpy() for task in tasks}, len(features))
    return features, labels
