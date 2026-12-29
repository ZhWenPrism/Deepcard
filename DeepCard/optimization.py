"""Fold-local loss construction and finite training updates."""
import numpy as np
import torch

if __package__:
    from .config import MULTICLASS_TASKS, BINARY_TASKS, NUM_SEVERITY
    from .data import add_gaussian_noise
    from .losses import MultiTaskLoss, compute_class_weights
else:
    from config import MULTICLASS_TASKS, BINARY_TASKS, NUM_SEVERITY
    from data import add_gaussian_noise
    from losses import MultiTaskLoss, compute_class_weights


def _make_loss(labels):
    """Build a MultiTaskLoss with inverse-frequency weights from the labels."""
    class_weights, pos_weights = {}, {}
    for t in MULTICLASS_TASKS:
        class_weights[t] = compute_class_weights(labels[t], NUM_SEVERITY)
    for t in BINARY_TASKS:
        y = np.asarray(labels[t]).astype(int)
        n_pos = max(int(y.sum()), 1)
        n_neg = max(len(y) - int(y.sum()), 1)
        pos_weights[t] = torch.tensor([n_neg / n_pos], dtype=torch.float32)
    return MultiTaskLoss(class_weights, pos_weights)


def _train_epoch(model, loader, criterion, optimizer, device, noise_std):
    model.train()
    for X, y in loader:
        X = add_gaussian_noise(X.to(device), noise_std)      # augmentation
        y = {t: v.to(device) for t, v in y.items()}
        optimizer.zero_grad()
        out, _ = model(X)
        loss, _ = criterion(out, y)
        if not torch.isfinite(loss):
            raise ValueError("training loss must be finite")
        loss.backward()
        if any(parameter.grad is not None and not torch.isfinite(parameter.grad).all()
               for parameter in model.parameters()):
            raise ValueError("training gradients must be finite")
        optimizer.step()


