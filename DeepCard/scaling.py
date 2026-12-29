"""Training-fitted z-score statistics and matrix transforms."""
import numpy as np


def _scaler_statistics(mean, std):
    if np.iscomplexobj(mean) or np.iscomplexobj(std):
        raise ValueError("scaler statistics must contain real values")
    mean, std = np.asarray(mean, dtype=float), np.asarray(std, dtype=float)
    if (mean.ndim != 1 or not mean.size or std.shape != mean.shape
            or not np.isfinite(mean).all() or not np.isfinite(std).all() or np.any(std <= 0)):
        raise ValueError("scaler statistics must be aligned finite vectors with positive scales")
    return mean, std


class ZScoreScaler:
    """z-score standardization with statistics fit on the TRAINING set only."""

    def __init__(self):
        self.mean_ = None
        self.std_ = None

    def fit(self, X):
        if np.iscomplexobj(X):
            raise ValueError("features must contain real values")
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or not X.shape[0] or not X.shape[1] or np.isinf(X).any():
            raise ValueError("fit requires a non-empty two-dimensional matrix without infinite values")
        if np.isnan(X).all(axis=0).any():
            raise ValueError("fit requires at least one finite observation per feature")
        with np.errstate(over="ignore", invalid="ignore"):
            mean = np.nanmean(X, axis=0)
            std = np.nanstd(X, axis=0)
        std[std == 0] = 1.0
        self.mean_, self.std_ = _scaler_statistics(mean, std)
        return self

    def transform(self, X):
        if self.mean_ is None or self.std_ is None:
            raise ValueError("the scaler must be fitted before transform")
        mean, std = _scaler_statistics(self.mean_, self.std_)
        if np.iscomplexobj(X):
            raise ValueError("features must contain real values")
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] != len(mean) or np.isinf(X).any():
            raise ValueError("transform requires a matrix with the fitted feature width and no infinite values")
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            result = (X - mean) / std
        if np.isinf(result).any():
            raise ValueError("standardized features must remain finite where observed")
        return result

    def fit_transform(self, X):
        return self.fit(X).transform(X)
