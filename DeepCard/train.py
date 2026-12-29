"""Training: stratified 5-fold cross-validation, Adam + cosine annealing + L2,
ensemble by averaging fold probabilities. See manuscript "Cross-validation and
evaluation logic".
"""
from math import isfinite
from numbers import Integral

import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.model_selection import StratifiedKFold

if __package__:
    from .config import (MULTICLASS_TASKS, BINARY_TASKS, NUM_SEVERITY,
                        MODEL, TRAIN, SEED)
    from .model import DeepCard
    from .losses import MultiTaskLoss, compute_class_weights
    from .data import EchoDataset, add_gaussian_noise
    from .validation import feature_matrix, training_labels
    from .prediction import ensemble_predict
    from .optimization import _make_loss, _train_epoch
else:
    from config import (MULTICLASS_TASKS, BINARY_TASKS, NUM_SEVERITY,
                        MODEL, TRAIN, SEED)
    from model import DeepCard
    from losses import MultiTaskLoss, compute_class_weights
    from data import EchoDataset, add_gaussian_noise
    from validation import feature_matrix, training_labels
    from prediction import ensemble_predict
    from optimization import _make_loss, _train_epoch


def cross_validate(X, labels, device="cpu"):
    """Stratified 5-fold CV. Returns the list of trained fold models (ensemble)."""
    for name in ("epochs", "batch_size", "cosine_T_max", "n_folds"):
        value = TRAIN[name]
        minimum = 2 if name == "n_folds" else 1
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value < minimum:
            raise ValueError(f"{name} must be an integer of at least {minimum}")
    for name in ("lr", "weight_decay", "gaussian_noise_std"):
        value = TRAIN[name]
        if not isfinite(value) or value < 0 or (name == "lr" and value == 0):
            raise ValueError(f"{name} must be finite and {'positive' if name == 'lr' else 'non-negative'}")
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    X = feature_matrix(X)
    labels = training_labels(labels, len(X))
    strat = labels[MULTICLASS_TASKS[0]]   # stratify on a primary task
    skf = StratifiedKFold(n_splits=TRAIN["n_folds"], shuffle=True, random_state=SEED)

    models = []
    for fold, (tr, _) in enumerate(skf.split(X, strat)):
        model = DeepCard(MODEL).to(device)
        fold_labels = {t: np.asarray(v)[tr] for t, v in labels.items()}
        criterion = _make_loss(fold_labels)
        optimizer = torch.optim.Adam(model.parameters(), lr=TRAIN["lr"],
                                     weight_decay=TRAIN["weight_decay"])
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=TRAIN["cosine_T_max"])

        ds = EchoDataset(X[tr], fold_labels)
        loader = DataLoader(ds, batch_size=TRAIN["batch_size"], shuffle=True)
        for _ in range(TRAIN["epochs"]):
            _train_epoch(model, loader, criterion, optimizer, device,
                         TRAIN["gaussian_noise_std"])
            scheduler.step()
        models.append(model)
        print(f"[fold {fold + 1}/{TRAIN['n_folds']}] training complete")
    return models
