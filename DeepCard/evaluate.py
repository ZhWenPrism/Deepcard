"""Evaluation metrics with bootstrap 95% confidence intervals.

Metrics follow the manuscript "Statistical analysis and performance evaluation":
sensitivity, specificity, precision, F1, accuracy, and AUC. 95% CIs are obtained
by bootstrap resampling (1,000 iterations).
"""
from numbers import Integral

import numpy as np
from sklearn.metrics import roc_auc_score, confusion_matrix, accuracy_score

if __package__:
    from .config import MULTICLASS_TASKS, BINARY_TASKS, BOOTSTRAP_N, SEED, NUM_SEVERITY
    from .validation import label_vector
else:
    from config import MULTICLASS_TASKS, BINARY_TASKS, BOOTSTRAP_N, SEED, NUM_SEVERITY
    from validation import label_vector


def _classification_metrics(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    sens = tp / (tp + fn) if (tp + fn) else 0.0
    spec = tn / (tn + fp) if (tn + fp) else 0.0
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    f1 = 2 * prec * sens / (prec + sens) if (prec + sens) else 0.0
    acc = (tp + tn) / (tp + tn + fp + fn)
    return dict(sensitivity=sens, specificity=spec, precision=prec,
                f1=f1, accuracy=acc)


def _probability_array(values):
    if np.iscomplexobj(values):
        raise ValueError("probabilities must contain real values")
    return np.asarray(values, dtype=float)


def binary_metrics(y_true, y_prob, threshold=0.5):
    y_true = label_vector(y_true, 2)
    y_prob = _probability_array(y_prob)
    if (y_prob.shape != y_true.shape or not np.isfinite(y_prob).all()
            or (y_prob < 0).any() or (y_prob > 1).any()):
        raise ValueError("binary probabilities must be aligned finite values in [0, 1]")
    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("threshold must be finite and in [0, 1]")
    metrics = _classification_metrics(y_true, (y_prob >= threshold).astype(int))
    auc = float("nan")
    if len(np.unique(y_true)) > 1:
        try:
            auc = roc_auc_score(y_true, y_prob)
        except ValueError:
            pass
    metrics["auc"] = auc
    return metrics


def bootstrap_ci(y_true, y_prob, metric="auc", n=BOOTSTRAP_N, seed=SEED):
    if isinstance(n, (bool, np.bool_)) or not isinstance(n, Integral) or n < 0:
        raise ValueError("n must be a non-negative integer")
    if metric not in binary_metrics(y_true, y_prob):
        raise ValueError(f"unknown binary metric: {metric}")
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true, dtype=np.int64)
    y_prob = _probability_array(y_prob)
    predicted = (y_prob >= 0.5).astype(int)
    vals = []
    for _ in range(n):
        idx = rng.integers(0, len(y_true), len(y_true))
        truth, probabilities = y_true[idx], y_prob[idx]
        if metric == "auc":
            if len(np.unique(truth)) == 2:
                vals.append(roc_auc_score(truth, probabilities))
        else:
            vals.append(_classification_metrics(truth, predicted[idx])[metric])
    if not vals:
        return (float("nan"), float("nan"))
    return (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5)))


def multiclass_accuracy(y_true, y_prob):
    y_true = label_vector(y_true, NUM_SEVERITY)
    y_prob = _probability_array(y_prob)
    if (y_prob.shape != (len(y_true), NUM_SEVERITY) or not np.isfinite(y_prob).all()
            or (y_prob < 0).any() or (y_prob > 1).any()
            or not np.allclose(y_prob.sum(axis=1), 1.0, rtol=0, atol=1e-6)):
        raise ValueError("multiclass probabilities must be aligned normalised severity distributions")
    return accuracy_score(y_true, y_prob.argmax(axis=1))


def evaluate_all(y_true_dict, preds):
    """Compute metrics for every task. Returns a nested dict."""
    results = {}
    for t in BINARY_TASKS:
        m = binary_metrics(y_true_dict[t], preds[t])
        m["auc_95ci"] = bootstrap_ci(y_true_dict[t], preds[t], "auc")
        results[t] = m
    for t in MULTICLASS_TASKS:
        results[t] = dict(accuracy=multiclass_accuracy(y_true_dict[t], preds[t]))
    return results
