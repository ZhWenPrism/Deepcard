"""Derived hemodynamic / structural indices and z-score standardization.

Implements the formulas described in the manuscript section "Quantitative
parameter extraction and feature engineering".
"""
import numpy as np
import pandas as pd

if __package__:
    from .scaling import ZScoreScaler, _scaler_statistics
else:
    from scaling import ZScoreScaler, _scaler_statistics


def add_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute the derived indices used by DeepCard and append them as columns.

    Raw inputs expected (when available): LVEDV, LVESV, LVEDD, LVESD, IVSd,
    LVPWd, MV_E, MV_A, e_septal, e_lateral, AV_Vmax, TR_Vmax, RAP, weight_kg,
    height_cm.
    """
    df = df.copy()

    def numeric(name):
        if np.iscomplexobj(df[name].to_numpy()):
            raise ValueError(f"{name}: measurements must contain real values")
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
