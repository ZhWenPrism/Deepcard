"""Batched probability averaging for trained fold models."""
from numbers import Integral

import numpy as np
import torch

if __package__:
    from .config import MULTICLASS_TASKS, BINARY_TASKS, NUM_SEVERITY
    from .validation import feature_matrix
else:
    from config import MULTICLASS_TASKS, BINARY_TASKS, NUM_SEVERITY
    from validation import feature_matrix


@torch.no_grad()
def ensemble_predict(models, X, device="cpu", batch_size=512):
    """Average predicted probabilities across the fold models."""
    models = tuple(models)
    if not models:
        raise ValueError("the ensemble must contain at least one model")
    if isinstance(batch_size, (bool, np.bool_)) or not isinstance(batch_size, Integral) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    X = feature_matrix(X)
    for model in models:
        model.to(device).eval()
    predictions = {task: np.empty((len(X), NUM_SEVERITY), dtype=np.float32) for task in MULTICLASS_TASKS}
    predictions.update({task: np.empty(len(X), dtype=np.float32) for task in BINARY_TASKS})
    for start in range(0, len(X), batch_size):
        end = start + batch_size
        batch = torch.as_tensor(X[start:end], dtype=torch.float32, device=device)
        probabilities = {task: np.zeros_like(predictions[task][start:end])
                         for task in MULTICLASS_TASKS + BINARY_TASKS}
        for model in models:
            outputs, _ = model(batch)
            tasks = MULTICLASS_TASKS + BINARY_TASKS
            for task in tasks:
                logits = outputs.get(task)
                expected = (len(batch), NUM_SEVERITY) if task in MULTICLASS_TASKS else (len(batch),)
                if not isinstance(logits, torch.Tensor) or tuple(logits.shape) != expected:
                    raise ValueError(f"{task}: ensemble logits must have shape {expected}")
            if not torch.stack([torch.isfinite(outputs[task]).all() for task in tasks]).all():
                raise ValueError("ensemble logits must be finite")
            for task in MULTICLASS_TASKS:
                logits = outputs[task]
                if logits.dtype in (torch.float16, torch.bfloat16):
                    logits = logits.float()
                probabilities[task] += torch.softmax(logits, dim=1).cpu().numpy()
            for task in BINARY_TASKS:
                logits = outputs[task]
                if logits.dtype in (torch.float16, torch.bfloat16):
                    logits = logits.float()
                probabilities[task] += torch.sigmoid(logits).cpu().numpy()
        for task, values in probabilities.items():
            predictions[task][start:end] = values / len(models)
    return predictions
