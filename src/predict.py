"""Prediction helpers used by the Streamlit app and the tests."""
import json
import joblib
import numpy as np
import pandas as pd

from .common import *

# Documented, project-specific risk bands (NOT certified industrial safety limits).
RISK_BANDS = [(0.20, "Low"), (None, "Moderate"), (0.80, "High"), (1.01, "Very high")]

# Plausible input ranges seen in the AI4I 2020 training data (used for input validation).
RANGES = {AIR: (295.0, 305.0), PROC: (305.0, 314.0), RPM: (1100, 3000),
          TORQUE: (3.0, 80.0), WEAR: (0, 260)}


def load_model():
    return joblib.load(MODEL_DIR / "binary_classifier" / "final_model.joblib")


def load_summary():
    return json.load(open(MET_DIR / "summary.json"))


def load_failure_models():
    return {l: joblib.load(MODEL_DIR / "failure_type_classifiers" / f"{l}.joblib") for l in FAIL_TYPES}


def make_row(product_type, air, process, rpm, torque, wear):
    """Build the one-row DataFrame the pipeline expects. Raises ValueError for bad input."""
    if product_type not in ("L", "M", "H"):
        raise ValueError("Product type must be L, M or H.")
    vals = {AIR: air, PROC: process, RPM: rpm, TORQUE: torque, WEAR: wear}
    for k, v in vals.items():
        if v is None or not np.isfinite(v):
            raise ValueError(f"{k} must be a finite number.")
    if rpm <= 0 or torque < 0 or wear < 0:
        raise ValueError("Speed must be positive; torque and tool wear cannot be negative.")
    return pd.DataFrame([{"Type": product_type, **vals}])


def input_warnings(row):
    """Soft warnings when an input is outside the range the model was trained on."""
    w = []
    r = row.iloc[0]
    for k, (lo, hi) in RANGES.items():
        if not lo <= r[k] <= hi:
            w.append(f"{k} = {r[k]:g} is outside the training range ({lo:g} to {hi:g}); the prediction is an extrapolation.")
    if r[PROC] <= r[AIR]:
        w.append("Process temperature is not above air temperature, which is unusual in the training data.")
    return w


def risk_category(p, threshold):
    if p < RISK_BANDS[0][0]:
        return "Low"
    if p < threshold:
        return "Moderate"
    if p < 0.80:
        return "High"
    return "Very high"


def predict_failure(model, row, threshold):
    p = float(model.predict_proba(row)[:, 1][0])
    return {"probability": p, "predicted_class": int(p >= threshold), "risk": risk_category(p, threshold)}


def predict_failure_types(fmodels, row):
    out = {}
    for lab, d in fmodels.items():
        p = float(d["model"].predict_proba(row)[:, 1][0])
        out[lab] = {"probability": p, "flag": bool(p >= d["threshold"]), "threshold": d["threshold"]}
    return out


def recommendations(row, result):
    """Inspection prompts based on the failure rules published in the AI4I 2020 dataset
    description (UCI). They describe how the synthetic data was generated; they are not
    certified engineering limits."""
    r, tips = row.iloc[0], []
    power = r[TORQUE] * r[RPM] * 2 * np.pi / 60
    strain_limit = {"L": 11000, "M": 12000, "H": 13000}[row.iloc[0]["Type"]]
    if r[WEAR] >= 200:
        tips.append("Tool wear is 200 min or more: the dataset describes tool-wear failures from about 200 to 240 min. Check tool condition.")
    if r[WEAR] * r[TORQUE] > strain_limit:
        tips.append(f"Wear x torque exceeds {strain_limit} for type {r['Type']}: possible overstrain. Check load and fixtures.")
    if power < 3500 or power > 9000:
        tips.append(f"Mechanical power is {power:,.0f} W, outside 3,500 to 9,000 W: check the drive and power supply.")
    if (r[PROC] - r[AIR]) < 8.6 and r[RPM] < 1380:
        tips.append("Small temperature difference (< 8.6 K) with low speed (< 1380 rpm): check heat dissipation and cooling.")
    if not tips:
        tips.append("No documented failure rule is triggered; follow the normal maintenance schedule.")
    if result["risk"] in ("High", "Very high"):
        tips.insert(0, "Model risk is high: plan an inspection before the next production run.")
    return tips
