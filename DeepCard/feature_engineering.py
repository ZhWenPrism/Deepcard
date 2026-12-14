"""Derived hemodynamic / structural indices and z-score standardization.

Implements the formulas described in the manuscript section "Quantitative
parameter extraction and feature engineering".
"""
import numpy as np
import pandas as pd


def add_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute the derived indices used by DeepCard and append them as columns.

    Raw inputs expected (when available): LVEDV, LVESV, LVEDD, LVESD, IVSd,
    LVPWd, MV_E, MV_A, e_septal, e_lateral, AV_Vmax, TR_Vmax, RAP, weight_kg,
    height_cm.
    """
    df = df.copy()

    def numeric(name):
        return df[name].astype(float)

    # Left-ventricular systolic function
    if {"LVEDV", "LVESV"}.issubset(df.columns):
        df["LVEF"] = (numeric("LVEDV") - numeric("LVESV")) / numeric("LVEDV") * 100.0
    if {"LVEDD", "LVESD"}.issubset(df.columns):
        df["FS"] = (numeric("LVEDD") - numeric("LVESD")) / numeric("LVEDD") * 100.0

    # Diastolic ratios
    if {"MV_E", "MV_A"}.issubset(df.columns):
        df["E_A_ratio"] = numeric("MV_E") / numeric("MV_A")
    if {"MV_E", "e_septal", "e_lateral"}.issubset(df.columns):
        e_mean = (numeric("e_septal") + numeric("e_lateral")) / 2.0
        df["E_e_ratio"] = numeric("MV_E") / e_mean

    # Simplified Bernoulli: peak gradient = 4 * Vmax^2  (V in m/s -> mmHg)
    if "AV_Vmax" in df.columns:
        df["AV_peak_grad"] = 4.0 * numeric("AV_Vmax") ** 2

    # Right-ventricular systolic pressure = 4 * (TR Vmax)^2 + RAP
    if {"TR_Vmax", "RAP"}.issubset(df.columns):
        df["RVSP"] = 4.0 * numeric("TR_Vmax") ** 2 + numeric("RAP")

    # Du Bois body-surface area (weight in kg, height in cm)
    if {"weight_kg", "height_cm"}.issubset(df.columns):
        df["BSA"] = 0.007184 * numeric("weight_kg") ** 0.425 * numeric("height_cm") ** 0.725

    # ASE left-ventricular mass and relative wall thickness (dimensions in cm)
    if {"LVEDD", "IVSd", "LVPWd"}.issubset(df.columns):
        df["LVM"] = 0.8 * (1.04 * ((numeric("LVEDD") + numeric("IVSd") + numeric("LVPWd")) ** 3
                                   - numeric("LVEDD") ** 3)) + 0.6
        df["RWT"] = (2.0 * numeric("LVPWd")) / numeric("LVEDD")

    return df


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
        return (X - mean) / std

    def fit_transform(self, X):
        return self.fit(X).transform(X)
