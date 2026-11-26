"""All publication-style figures. Run:  python -m src.figures
Each function returns the matplotlib figure and saves it into results/figures/.
"""
import json
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_curve

from .common import *

C_OK, C_FAIL = PALETTE["ok"], PALETTE["fail"]
SHORT = {AIR: "Air temp [K]", PROC: "Process temp [K]", RPM: "Speed [rpm]",
         TORQUE: "Torque [Nm]", WEAR: "Tool wear [min]"}


def _df():
    d = load_raw()
    d["Status"] = d[TARGET].map({0: "No failure", 1: "Failure"})
    return d


def fig01_target():
    d = _df(); vc = d["Status"].value_counts()[["No failure", "Failure"]]
    fig, ax = plt.subplots(figsize=(5.5, 4))
    bars = ax.bar(vc.index, vc.values, color=[C_OK, C_FAIL], width=0.55)
    for b, v in zip(bars, vc.values):
        ax.text(b.get_x() + b.get_width() / 2, v + 100, f"{v:,}\n({v / len(d):.1%})", ha="center")
    ax.set_ylabel("Number of machine records"); ax.set_ylim(0, 11500)
    ax.set_title("Target class distribution (n = 10,000)")
    save_fig(fig, "fig01_target_distribution", pdf=True); return fig


def fig02_type():
    d = _df(); g = d.groupby("Type")[TARGET].agg(["count", "mean"]).loc[["L", "M", "H"]]
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.8))
    ax[0].bar(g.index, g["count"], color=C_OK, width=0.55)
    for i, v in enumerate(g["count"]): ax[0].text(i, v + 80, f"{v:,}", ha="center")
    ax[0].set_title("(a) Records per product type"); ax[0].set_xlabel("Product quality type"); ax[0].set_ylabel("Records")
    ax[1].bar(g.index, g["mean"] * 100, color=C_FAIL, width=0.55)
    for i, v in enumerate(g["mean"] * 100): ax[1].text(i, v + 0.1, f"{v:.2f}%", ha="center")
    ax[1].set_title("(b) Failure rate per product type"); ax[1].set_xlabel("Product quality type"); ax[1].set_ylabel("Failure rate [%]")
    fig.suptitle("Product type distribution and failure frequency", y=1.03)
    save_fig(fig, "fig02_product_type", pdf=True); return fig


def fig03_distributions():
    d = _df(); fig, axes = plt.subplots(2, 3, figsize=(12, 6.5))
    for ax, c in zip(axes.ravel(), BASE_NUM):
        sns.histplot(data=d, x=c, hue="Status", stat="density", common_norm=False, bins=35,
                     palette={"No failure": C_OK, "Failure": C_FAIL}, ax=ax, element="step", alpha=0.35)
        ax.set_title(SHORT[c]); ax.set_xlabel(c); ax.set_ylabel("Density")
        if ax is not axes[0, 0]:
            leg = ax.get_legend()
            if leg: leg.remove()
    axes[1, 2].axis("off")
    fig.suptitle("Feature distributions for failed and healthy machines", y=1.0)
    fig.tight_layout(); save_fig(fig, "fig03_feature_distributions", pdf=True); return fig


def fig04_outliers():
    d = _df(); fig, axes = plt.subplots(1, 5, figsize=(14, 4))
    for ax, c in zip(axes, BASE_NUM):
        sns.boxplot(data=d, x="Status", y=c, hue="Status", ax=ax, legend=False, fliersize=2,
                    palette={"No failure": C_OK, "Failure": C_FAIL}, order=["No failure", "Failure"])
        ax.set_xlabel(""); ax.set_title(SHORT[c], fontsize=11)
    fig.suptitle("Box plots for outlier inspection", y=1.02)
    fig.tight_layout(); save_fig(fig, "fig04_outlier_boxplots", pdf=True); return fig


def fig05_corr():
    d = load_raw(); cols = BASE_NUM + [TARGET]
    cm = d[cols].corr().rename(index=SHORT, columns=SHORT)
    cm = cm.rename(index={TARGET: "Machine failure"}, columns={TARGET: "Machine failure"})
    fig, ax = plt.subplots(figsize=(7, 5.8))
    sns.heatmap(cm, annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1, ax=ax, square=True,
                cbar_kws={"label": "Pearson correlation"})
    ax.set_title("Correlation matrix (numeric features and target)")
    save_fig(fig, "fig05_correlation", pdf=True); return fig


def fig06_temp_speed():
    d = _df().sample(frac=1, random_state=1); fig, ax = plt.subplots(1, 2, figsize=(11, 4.4))
    for a, c in zip(ax, [AIR, PROC]):
        for s, col, z, al, sz in [("No failure", C_OK, 1, 0.25, 8), ("Failure", C_FAIL, 2, 0.9, 16)]:
            q = d[d.Status == s]; a.scatter(q[c], q[RPM], s=sz, c=col, alpha=al, label=s, zorder=z, linewidths=0)
        a.set_xlabel(c); a.set_ylabel(RPM); a.legend(markerscale=1.5)
    ax[0].set_title("(a) Air temperature vs speed"); ax[1].set_title("(b) Process temperature vs speed")
    fig.suptitle("Temperature versus rotational speed", y=1.02)
    save_fig(fig, "fig06_temperature_vs_speed", pdf=True); return fig


def fig07_torque_speed():
    d = _df().sample(frac=1, random_state=1); fig, ax = plt.subplots(figsize=(7, 5))
    for s, col, z, al, sz in [("No failure", C_OK, 1, 0.25, 8), ("Failure", C_FAIL, 2, 0.9, 18)]:
        q = d[d.Status == s]; ax.scatter(q[RPM], q[TORQUE], s=sz, c=col, alpha=al, label=s, zorder=z, linewidths=0)
    ax.set_xlabel(RPM); ax.set_ylabel(TORQUE); ax.legend(markerscale=1.5)
    ax.set_title("Torque versus rotational speed")
    save_fig(fig, "fig07_torque_vs_speed", pdf=True); return fig


def fig08_wear():
    d = _df(); fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    sns.boxplot(data=d, x="Status", y=WEAR, hue="Status", legend=False, ax=ax[0], order=["No failure", "Failure"],
                palette={"No failure": C_OK, "Failure": C_FAIL}); ax[0].set_xlabel(""); ax[0].set_title("(a) Tool wear by outcome")
    d["bin"] = pd.cut(d[WEAR], bins=[0, 50, 100, 150, 200, 260], include_lowest=True, labels=["0-50", "51-100", "101-150", "151-200", "201-260"])
    r = d.groupby("bin", observed=True)[TARGET].mean() * 100
    ax[1].bar([str(i) for i in r.index], r.values, color=C_FAIL, width=0.6)
    ax[1].set_xlabel("Tool wear band [min]"); ax[1].set_ylabel("Failure rate [%]"); ax[1].set_title("(b) Failure rate by wear band")
    fig.suptitle("Tool wear versus machine failure", y=1.03)
    save_fig(fig, "fig08_tool_wear", pdf=True); return fig


def fig09_failure_types():
    d = load_raw(); n = d[FAIL_TYPES].sum().sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar([f"{k}\n{FAIL_NAMES[k].replace(' failure', '')}" for k in n.index], n.values, color=C_FAIL, width=0.6)
    for b, v in zip(bars, n.values): ax.text(b.get_x() + b.get_width() / 2, v + 2, str(v), ha="center")
    ax.set_ylabel("Positive records"); ax.set_title("Failure-mode counts (labels can overlap)")
    save_fig(fig, "fig09_failure_modes", pdf=True); return fig


def fig10_pairplot():
    d = _df().sample(3000, random_state=3)
    d2 = d.rename(columns=SHORT)
    g = sns.pairplot(d2, vars=list(SHORT.values()), hue="Status", palette={"No failure": C_OK, "Failure": C_FAIL},
                     plot_kws={"s": 8, "alpha": 0.5, "linewidth": 0}, diag_kind="kde", height=2)
    g.figure.suptitle("Pairwise feature relationships (3,000-row sample)", y=1.02)
    save_fig(g.figure, "fig10_pairplot"); return g.figure


# ----------------------------------------------------------------- model figures
def _res():
    return pd.read_csv(MET_DIR / "model_comparison.csv")


def fig11_model_comparison():
    r = _res(); order = r.sort_values("cv_pr_auc")
    fig, ax = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    y = np.arange(len(order))
    ax[0].barh(y, order.cv_pr_auc, xerr=order.cv_pr_auc_std, color=C_OK, height=0.6, capsize=3)
    ax[0].set_yticks(y); ax[0].set_yticklabels(order.model)
    ax[0].set_xlabel("5-fold CV PR-AUC (training set)"); ax[0].set_title("(a) Cross-validated PR-AUC")
    w = 0.27
    for i, (k, lab, col) in enumerate([("test_recall", "Recall", C_FAIL), ("test_precision", "Precision", C_OK), ("test_f1", "F1", PALETTE["gold"])]):
        ax[1].barh(y + (i - 1) * w, order[k], height=w, label=lab, color=col)
    ax[1].set_xlabel("Hold-out test score (threshold 0.5)"); ax[1].set_title("(b) Failure-class metrics on test set"); ax[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3)
    fig.suptitle("Model comparison against the dummy baseline", y=1.0)
    fig.tight_layout(); save_fig(fig, "fig11_model_comparison", pdf=True); return fig


def _probs():
    return pd.read_csv(MET_DIR / "test_probabilities.csv", index_col=0)


def fig12_roc_pr():
    P = _probs(); y = P.y_true; cols = [c for c in P.columns if c != "y_true" and c != "Dummy baseline"]
    pal = sns.color_palette("colorblind", len(cols))
    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    for c, col in zip(cols, pal):
        f, t, _ = roc_curve(y, P[c]); ax[0].plot(f, t, color=col, label=c, lw=1.6)
        p, rc, _ = precision_recall_curve(y, P[c]); ax[1].plot(rc, p, color=col, label=c, lw=1.6)
    ax[0].plot([0, 1], [0, 1], "k--", lw=0.8, label="Chance"); ax[1].axhline(y.mean(), color="k", ls="--", lw=0.8, label="Baseline prevalence")
    ax[0].set_xlabel("False positive rate"); ax[0].set_ylabel("True positive rate"); ax[0].set_title("(a) ROC curves")
    ax[1].set_xlabel("Recall"); ax[1].set_ylabel("Precision"); ax[1].set_title("(b) Precision-recall curves")
    ax[1].legend(fontsize=8, loc="upper right")
    fig.suptitle("ROC and precision-recall curves on the test set", y=1.0)
    save_fig(fig, "fig12_roc_pr_curves", pdf=True); return fig


def fig13_confusion():
    s = json.load(open(MET_DIR / "summary.json")); P = _probs()
    names = ["Dummy baseline", "Logistic Regression", s["selected_model"]]
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.9))
    for a, n in zip(ax, names):
        thr = 0.5 if n != s["selected_model"] else s["decision_threshold"]
        cm = confusion_matrix(P.y_true, (P[n] >= thr).astype(int), labels=[0, 1])
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=a, xticklabels=["Healthy", "Failure"], yticklabels=["Healthy", "Failure"])
        a.set_title(f"{n}\n(threshold {thr:.2f})", fontsize=11); a.set_xlabel("Predicted"); a.set_ylabel("Actual")
    fig.suptitle("Confusion matrices on the held-out test set", y=1.04)
    save_fig(fig, "fig13_confusion_matrices", pdf=True); return fig


def fig14_failure_types():
    f = pd.read_csv(MET_DIR / "failure_type_metrics.csv"); x = np.arange(len(f)); w = 0.27
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for i, (k, col) in enumerate([("precision", C_OK), ("recall", C_FAIL), ("f1", PALETTE["gold"])]):
        ax.bar(x + (i - 1) * w, f[k], width=w, label=k.capitalize(), color=col)
    ax.set_xticks(x); ax.set_xticklabels([f"{l}\n(n={n})" for l, n in zip(f.label, f.positives_test)])
    ax.set_ylim(0, 1.1); ax.set_ylabel("Score"); ax.legend(ncol=3, loc="upper center")
    ax.set_title("Per-label results for failure-mode classifiers (n = test positives)")
    save_fig(fig, "fig14_failure_type_scores", pdf=True); return fig


def make_all():
    set_style()
    for fn in [fig01_target, fig02_type, fig03_distributions, fig04_outliers, fig05_corr, fig06_temp_speed,
               fig07_torque_speed, fig08_wear, fig09_failure_types, fig10_pairplot, fig11_model_comparison,
               fig12_roc_pr, fig13_confusion, fig14_failure_types]:
        fn(); plt.close("all"); print("saved", fn.__name__)


if __name__ == "__main__":
    make_all()
