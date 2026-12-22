"""Composite weighted multi-task loss.

Total loss = weighted sum of individual task losses:
  * multi-class tasks  -> weighted cross-entropy (class weights inverse to freq.)
  * binary tasks       -> weighted BCE-with-logits (pos_weight inverse to freq.)
See manuscript "Model training strategy and optimization".
"""
from math import isfinite

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

if __package__:
    from .config import MULTICLASS_TASKS, BINARY_TASKS, NUM_SEVERITY
    from .validation import label_vector
else:
    from config import MULTICLASS_TASKS, BINARY_TASKS, NUM_SEVERITY
    from validation import label_vector


class MultiTaskLoss(nn.Module):
    def __init__(self, class_weights=None, pos_weights=None, task_weights=None):
        super().__init__()
        self.class_weights = dict(class_weights or {})   # {task: tensor(NUM_SEVERITY)}
        self.pos_weights = dict(pos_weights or {})       # {task: tensor(1)}
        self.task_weights = dict(task_weights or {})     # {task: float}
        if (set(self.class_weights) - set(MULTICLASS_TASKS)
                or set(self.pos_weights) - set(BINARY_TASKS)
                or set(self.task_weights) - set(MULTICLASS_TASKS + BINARY_TASKS)):
            raise ValueError("loss weights contain unknown task names")
        for weight in self.class_weights.values():
            if (not isinstance(weight, torch.Tensor) or weight.ndim != 1 or weight.numel() != NUM_SEVERITY
                    or not torch.isfinite(weight).all() or (weight < 0).any() or not (weight > 0).any()):
                raise ValueError("class weights must have one finite non-negative value per severity class and a positive weight")
        for weight in self.pos_weights.values():
            if (not isinstance(weight, torch.Tensor) or weight.numel() != 1
                    or not torch.isfinite(weight).all() or (weight < 0).any()):
                raise ValueError("positive-class weights must be finite non-negative scalars")
        resolved = [self.task_weights.get(t, 1.0) for t in MULTICLASS_TASKS + BINARY_TASKS]
        if any(not isfinite(w) or w < 0 for w in resolved) or not any(w > 0 for w in resolved):
            raise ValueError("task weights must be finite non-negative values with a positive weight")

        self.class_weights = {task: value.detach().clone() for task, value in self.class_weights.items()}
        self.pos_weights = {task: value.detach().clone() for task, value in self.pos_weights.items()}

    def forward(self, outputs, targets):
        total = 0.0
        logs = {}
        for t in MULTICLASS_TASKS:
            if self.task_weights.get(t, 1.0) == 0:
                logs[t] = 0.0
                continue
            w = self.class_weights.get(t)
            if w is not None:
                w = w.to(device=outputs[t].device, dtype=outputs[t].dtype)
            target = targets[t].long()
            active = target[target != -100]
            if not active.numel() or (w is not None and not w[active].sum()):
                loss = outputs[t][..., :0].sum()
            else:
                loss = F.cross_entropy(outputs[t], target, weight=w)
            total = total + self.task_weights.get(t, 1.0) * loss
            logs[t] = float(loss.detach())
        for t in BINARY_TASKS:
            if self.task_weights.get(t, 1.0) == 0:
                logs[t] = 0.0
                continue
            pw = self.pos_weights.get(t)
            if pw is not None:
                pw = pw.to(device=outputs[t].device, dtype=outputs[t].dtype)
            loss = F.binary_cross_entropy_with_logits(
                outputs[t], targets[t].to(dtype=outputs[t].dtype), pos_weight=pw)
            total = total + self.task_weights.get(t, 1.0) * loss
            logs[t] = float(loss.detach())
        return total, logs


def compute_class_weights(labels, num_classes):
    """Inverse-frequency class weights for weighted cross-entropy."""
    labels = label_vector(labels, num_classes)
    counts = np.bincount(labels, minlength=num_classes).astype(float)
    counts[counts == 0] = 1.0
    w = counts.sum() / (num_classes * counts)
    return torch.tensor(w, dtype=torch.float32)
