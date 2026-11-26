"""Shared helpers for MachineSense AI: paths, data loading, features, plot style."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
RAW_CSV = ROOT / "data" / "raw" / "ai4i2020.csv"
FIG_DIR = ROOT / "results" / "figures"
MET_DIR = ROOT / "results" / "metrics"
MODEL_DIR = ROOT / "models"
SEED = 42

AIR, PROC, RPM, TORQUE, WEAR = ("Air temperature [K]", "Process temperature [K]",
                                "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]")
BASE_NUM = [AIR, PROC, RPM, TORQUE, WEAR]
ENG = ["Temp difference [K]", "Power [W]", "Wear x Torque"]
TARGET = "Machine failure"
FAIL_TYPES = ["TWF", "HDF", "PWF", "OSF", "RNF"]
FAIL_NAMES = {"TWF": "Tool wear failure", "HDF": "Heat dissipation failure",
              "PWF": "Power failure", "OSF": "Overstrain failure", "RNF": "Random failure"}
DROP = ["UDI", "Product ID"]


def load_raw():
    """Load the untouched AI4I 2020 csv."""
    return pd.read_csv(RAW_CSV)


def get_xy(df):
    """Predictors (Type + 5 sensor values) and the binary target."""
    return df[["Type"] + BASE_NUM].copy(), df[TARGET].copy()


def split_data(df):
    """Single 80/20 stratified split used everywhere in the project."""
    X, y = get_xy(df)
    return train_test_split(X, y, test_size=0.2, random_state=SEED, stratify=y)


def add_features(X):
    """Three physics-motivated features (all computed from the 5 sensor columns only)."""
    X = X.copy()
    X[ENG[0]] = X[PROC] - X[AIR]
    X[ENG[1]] = X[TORQUE] * X[RPM] * 2 * np.pi / 60.0   # mechanical power in watts
    X[ENG[2]] = X[WEAR] * X[TORQUE]                      # strain proxy for overstrain
    return X


def make_preprocessor():
    """Feature engineering + one-hot for Type + scaling. Fit on training data only."""
    ct = ColumnTransformer([
        ("num", StandardScaler(), BASE_NUM + ENG),
        ("cat", OneHotEncoder(categories=[["H", "L", "M"]], handle_unknown="ignore"), ["Type"]),
    ])
    return Pipeline([("features", FunctionTransformer(add_features)), ("columns", ct)])


def feature_names(prep):
    return [n.split("__", 1)[1] for n in prep.named_steps["columns"].get_feature_names_out()]


def set_style():
    """Academic figure style: serif font, white background."""
    import matplotlib as mpl
    from matplotlib import font_manager
    have = {f.name for f in font_manager.fontManager.ttflist}
    serif = "Times New Roman" if "Times New Roman" in have else "DejaVu Serif"
    mpl.rcParams.update({
        "font.family": "serif", "font.serif": [serif], "font.size": 11,
        "axes.titlesize": 13, "axes.labelsize": 11, "legend.fontsize": 10,
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "axes.spines.top": False, "axes.spines.right": False,
        "figure.dpi": 110, "savefig.dpi": 300, "savefig.bbox": "tight",
        "mathtext.fontset": "stix",
    })


PALETTE = {"ok": "#2F5D8A", "fail": "#B03A2E", "grey": "#7F8C8D", "gold": "#B7950B"}


def save_fig(fig, name, pdf=False):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{name}.png", dpi=300)
    if pdf:
        fig.savefig(FIG_DIR / f"{name}.pdf")
