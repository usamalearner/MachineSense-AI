"""SHAP analysis for the selected model. Run:  python -m src.explainability"""
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from .common import *



def load_final():
    return joblib.load(MODEL_DIR / "binary_classifier" / "final_model.joblib")


def shap_values(model, X):
    """Return (feature matrix as DataFrame, SHAP values for the failure class)."""
    prep, clf = model.named_steps["prep"], model.named_steps["clf"]
    Xt = pd.DataFrame(prep.transform(X), columns=feature_names(prep), index=X.index)
    exp = shap.TreeExplainer(clf)
    sv = exp.shap_values(Xt)
    if isinstance(sv, list):
        sv = sv[1]
    elif getattr(sv, "ndim", 2) == 3:
        sv = sv[:, :, 1]
    base = exp.expected_value
    base = float(np.ravel(base)[-1])
    return Xt, np.asarray(sv), base


def unscaled(prep, Xt, X):
    """Real-unit values for dependence plot axes (SHAP is computed on scaled features)."""
    eng = add_features(X)
    return eng[BASE_NUM + ENG].copy()


def make_all():
    set_style()
    model = load_final()
    df = load_raw(); X_tr, X_te, y_tr, y_te = split_data(df)
    Xt, sv, base = shap_values(model, X_te)
    names = list(Xt.columns)
    real = unscaled(model.named_steps["prep"], Xt, X_te)

    # global importance
    imp = pd.Series(np.abs(sv).mean(0), index=names).sort_values()
    imp.to_csv(MET_DIR / "shap_importance.csv", header=["mean_abs_shap"])
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.barh(imp.index, imp.values, color=PALETTE["ok"])
    ax.set_xlabel("Mean |SHAP value| (model output units)"); ax.set_title("Global feature importance (SHAP)")
    save_fig(fig, "fig15_shap_importance", pdf=True); plt.close(fig)

    # beeswarm
    plt.figure(figsize=(8, 5.2))
    shap.summary_plot(sv, Xt, show=False, plot_size=None, max_display=12)
    plt.title("SHAP beeswarm summary (test set)"); plt.xlabel("SHAP value (impact on failure score)")
    save_fig(plt.gcf(), "fig16_shap_beeswarm", pdf=True); plt.close("all")

    # dependence plots in real units
    top4 = [WEAR, TORQUE, AIR, PROC]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    for ax, f in zip(axes.ravel(), top4):
        j = names.index(f)
        sc = ax.scatter(real[f], sv[:, j], c=real[TORQUE] if f != TORQUE else real[RPM], cmap="viridis", s=10, alpha=0.7)
        ax.axhline(0, color="k", lw=0.6); ax.set_xlabel(f); ax.set_ylabel("SHAP value")
    fig.suptitle("SHAP dependence plots in physical units", y=1.0)
    fig.tight_layout(); save_fig(fig, "fig17_shap_dependence", pdf=True); plt.close(fig)

    # one explained failure and one healthy example
    proba = model.predict_proba(X_te)[:, 1]
    i_fail = int(np.argmax(np.where(y_te.values == 1, proba, -1)))
    i_ok = int(np.argmin(np.where(y_te.values == 0, proba, 2)))
    for tag, i in [("failure", i_fail), ("healthy", i_ok)]:
        e = shap.Explanation(sv[i], base_values=base, data=real.iloc[i].values, feature_names=names)
        plt.figure(figsize=(8, 4.5))
        shap.plots.waterfall(e, show=False, max_display=9)
        plt.title(f"Local explanation: test record {X_te.index[i]} ({tag}, p = {proba[i]:.2f})")
        save_fig(plt.gcf(), f"fig18_shap_waterfall_{tag}"); plt.close("all")

    # direction summary (correlation between feature value and SHAP value) for the discussion
    rows = []
    for f in names:
        j = names.index(f)
        if f in real.columns:
            c = np.corrcoef(real[f], sv[:, j])[0, 1]
            rows.append({"feature": f, "mean_abs_shap": float(np.abs(sv[:, j]).mean()), "value_vs_shap_corr": float(c)})
    pd.DataFrame(rows).sort_values("mean_abs_shap", ascending=False).to_csv(MET_DIR / "shap_direction.csv", index=False)
    print(imp.sort_values(ascending=False))


if __name__ == "__main__":
    make_all()
