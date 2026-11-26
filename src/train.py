"""Train and compare 6 models against a dummy baseline, tune the best, train failure-type models.
Run:  python -m src.train
"""
import json, time, warnings
import joblib
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (f1_score, hamming_loss, precision_score, recall_score,
                             confusion_matrix)
from sklearn.model_selection import (RandomizedSearchCV, StratifiedKFold, cross_val_predict,
                                     cross_validate)
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from .common import *
from .evaluate import binary_metrics, best_f1_threshold

warnings.filterwarnings("ignore")
CV = StratifiedKFold(5, shuffle=True, random_state=SEED)
SCORING = {"recall": "recall", "precision": "precision", "f1": "f1",
           "roc_auc": "roc_auc", "pr_auc": "average_precision"}


def candidate_models(pos_weight):
    return {
        "Dummy baseline": DummyClassifier(strategy="prior"),
        "Logistic Regression": LogisticRegression(max_iter=2000, class_weight="balanced"),
        "Decision Tree": DecisionTreeClassifier(max_depth=6, class_weight="balanced", random_state=SEED),
        "Random Forest": RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample",
                                                n_jobs=-1, random_state=SEED),
        "SVM (RBF)": SVC(probability=True, class_weight="balanced", random_state=SEED),
        "XGBoost": XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=4,
                                 scale_pos_weight=pos_weight, eval_metric="logloss",
                                 n_jobs=-1, random_state=SEED),
        "LightGBM": LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=15,
                                   scale_pos_weight=pos_weight, n_jobs=-1, random_state=SEED,
                                   verbose=-1),
    }


SEARCH = {
    "Random Forest": {"clf__n_estimators": [200, 400, 600], "clf__max_depth": [6, 10, 16, None],
                      "clf__min_samples_leaf": [1, 2, 5], "clf__max_features": ["sqrt", 0.5]},
    "XGBoost": {"clf__n_estimators": [150, 300, 500], "clf__max_depth": [3, 4, 6],
                "clf__learning_rate": [0.02, 0.05, 0.1], "clf__subsample": [0.7, 0.9, 1.0],
                "clf__colsample_bytree": [0.7, 0.9, 1.0]},
    "LightGBM": {"clf__n_estimators": [150, 300, 500], "clf__num_leaves": [7, 15, 31],
                 "clf__learning_rate": [0.02, 0.05, 0.1], "clf__min_child_samples": [10, 20, 40],
                 "clf__subsample": [0.7, 0.9, 1.0], "clf__subsample_freq": [1],
                 "clf__colsample_bytree": [0.7, 0.9, 1.0]},
    "SVM (RBF)": {"clf__C": [0.5, 1, 3, 10], "clf__gamma": ["scale", 0.05, 0.2]},
    "Logistic Regression": {"clf__C": [0.01, 0.1, 1, 10]},
    "Decision Tree": {"clf__max_depth": [3, 4, 5, 6, 8], "clf__min_samples_leaf": [1, 5, 10, 20]},
}


def pipe(model):
    return Pipeline([("prep", make_preprocessor()), ("clf", model)])


def cv_row(name, stage, cv, met):
    return {"model": name, "stage": stage,
            **{f"cv_{k}": cv[f"test_{k}"].mean() for k in SCORING},
            **{f"cv_{k}_std": cv[f"test_{k}"].std() for k in SCORING},
            **{f"test_{k}": v for k, v in met.items()}}


def clean(v):
    return v.item() if hasattr(v, "item") else v


def main():
    for d in (MET_DIR, MODEL_DIR / "binary_classifier", MODEL_DIR / "failure_type_classifiers",
              ROOT / "results" / "experiment_results", ROOT / "data" / "processed"):
        d.mkdir(parents=True, exist_ok=True)
    df = load_raw()
    X_tr, X_te, y_tr, y_te = split_data(df)
    idx_tr, idx_te = X_tr.index, X_te.index
    pos_weight = float((y_tr == 0).sum() / (y_tr == 1).sum())
    pd.concat([X_tr, y_tr], axis=1).to_csv(ROOT / "data/processed/train.csv")
    pd.concat([X_te, y_te], axis=1).to_csv(ROOT / "data/processed/test.csv")

    # 1. cross-validate every model on the training set only
    models = candidate_models(pos_weight)
    rows, fitted, tests = [], {}, {}
    for name, m in models.items():
        p = pipe(m)
        cv = cross_validate(p, X_tr, y_tr, cv=CV, scoring=SCORING)
        t0 = time.perf_counter(); p.fit(X_tr, y_tr); fit_t = time.perf_counter() - t0
        t0 = time.perf_counter(); proba = p.predict_proba(X_te)[:, 1]; pred_t = time.perf_counter() - t0
        met = binary_metrics(y_te, proba)
        r = cv_row(name, "default", cv, met)
        r.update({"fit_seconds": fit_t, "predict_seconds": pred_t})
        rows.append(r); fitted[name] = p; tests[name] = proba
        print(f"{name:22s} CV PR-AUC {r['cv_pr_auc']:.3f}  test recall {met['recall']:.3f}  F1 {met['f1']:.3f}")
    base = pd.DataFrame(rows)

    # 2. tune the three strongest models (ranked by CV PR-AUC)
    real = base[base.model != "Dummy baseline"].sort_values("cv_pr_auc", ascending=False)
    top = real.model.head(3).tolist()
    tuned_rows, tuned = [], {}
    for name in top:
        t0 = time.perf_counter()
        rs = RandomizedSearchCV(pipe(clone(models[name])), SEARCH[name], n_iter=15, cv=CV,
                                scoring="average_precision", random_state=SEED, n_jobs=-1)
        rs.fit(X_tr, y_tr)
        best = rs.best_estimator_
        proba = best.predict_proba(X_te)[:, 1]
        met = binary_metrics(y_te, proba)
        cv = cross_validate(best, X_tr, y_tr, cv=CV, scoring=SCORING)
        r = cv_row(name + " (tuned)", "tuned", cv, met)
        r["best_params"] = json.dumps({k.replace("clf__", ""): clean(v) for k, v in rs.best_params_.items()})
        r["tune_seconds"] = time.perf_counter() - t0
        tuned_rows.append(r); tuned[name + " (tuned)"] = best; tests[name + " (tuned)"] = proba
        print(f"tuned {name:18s} CV PR-AUC {r['cv_pr_auc']:.3f}  test recall {met['recall']:.3f}")
    allres = pd.concat([base, pd.DataFrame(tuned_rows)], ignore_index=True)
    allres.to_csv(MET_DIR / "model_comparison.csv", index=False)

    # 3. pick the final model using CV scores only (the test set never chooses the winner)
    cand = allres[allres.model != "Dummy baseline"].sort_values(["cv_pr_auc", "cv_f1"], ascending=False)
    winner = cand.iloc[0]["model"]
    final = tuned.get(winner, fitted.get(winner))
    oof = cross_val_predict(clone(final), X_tr, y_tr, cv=CV, method="predict_proba")[:, 1]
    thr = best_f1_threshold(y_tr, oof)
    final_proba = final.predict_proba(X_te)[:, 1]
    summary = {
        "selected_model": winner,
        "selection_rule": "highest 5-fold CV PR-AUC on the training set, F1 as tie-break",
        "decision_threshold": thr,
        "threshold_rule": "maximises F1 on out-of-fold training predictions",
        "test_metrics_default_0.5": binary_metrics(y_te, final_proba, 0.5),
        "test_metrics_tuned_threshold": binary_metrics(y_te, final_proba, thr),
        "n_rows": int(len(df)), "n_train": int(len(X_tr)), "n_test": int(len(X_te)),
        "failures_total": int(df[TARGET].sum()), "failures_train": int(y_tr.sum()),
        "failures_test": int(y_te.sum()), "seed": SEED,
    }
    joblib.dump(final, MODEL_DIR / "binary_classifier" / "final_model.joblib")
    for n, p in {**fitted, **tuned}.items():
        safe = n.replace(" ", "_").replace("(", "").replace(")", "")
        joblib.dump(p, ROOT / "results/experiment_results" / (safe + ".joblib"))
    pd.DataFrame({"y_true": y_te.values, **tests}, index=y_te.index).to_csv(MET_DIR / "test_probabilities.csv")
    print("SELECTED:", winner, "threshold", thr)

    # 4. failure-type classifiers (multi-label: one binary model per label)
    Yall = df[FAIL_TYPES]
    Y_tr, Y_te = Yall.loc[idx_tr], Yall.loc[idx_te]
    ft_rows, preds = [], {}
    for lab in FAIL_TYPES:
        m = pipe(RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample",
                                        min_samples_leaf=2, n_jobs=-1, random_state=SEED))
        m.fit(X_tr, Y_tr[lab])
        pr = m.predict_proba(X_te)[:, 1]
        o = cross_val_predict(clone(m), X_tr, Y_tr[lab], cv=CV, method="predict_proba")[:, 1]
        t = best_f1_threshold(Y_tr[lab], o)
        pd_ = (pr >= t).astype(int); preds[lab] = pd_
        tn, fp, fn, tp = confusion_matrix(Y_te[lab], pd_, labels=[0, 1]).ravel()
        ft_rows.append({"label": lab, "name": FAIL_NAMES[lab],
                        "positives_train": int(Y_tr[lab].sum()), "positives_test": int(Y_te[lab].sum()),
                        "threshold": t, "precision": precision_score(Y_te[lab], pd_, zero_division=0),
                        "recall": recall_score(Y_te[lab], pd_, zero_division=0),
                        "f1": f1_score(Y_te[lab], pd_, zero_division=0),
                        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
                        "reliable": bool(Y_te[lab].sum() >= 10)})
        joblib.dump({"model": m, "threshold": t}, MODEL_DIR / "failure_type_classifiers" / f"{lab}.joblib")
    P = pd.DataFrame(preds, index=Y_te.index)[FAIL_TYPES]
    ft_df = pd.DataFrame(ft_rows)
    ft_df.to_csv(MET_DIR / "failure_type_metrics.csv", index=False)
    summary["failure_type_overall"] = {
        "micro_f1": f1_score(Y_te, P, average="micro", zero_division=0),
        "macro_f1": f1_score(Y_te, P, average="macro", zero_division=0),
        "hamming_loss": hamming_loss(Y_te, P)}
    nmode = df[FAIL_TYPES].sum(axis=1)
    summary["label_facts"] = {
        "rows_with_two_or_more_modes": int((nmode >= 2).sum()),
        "failures_without_any_mode": int(((df[TARGET] == 1) & (nmode == 0)).sum()),
        "mode_labels_without_machine_failure": int(((df[TARGET] == 0) & (nmode > 0)).sum())}
    json.dump(summary, open(MET_DIR / "summary.json", "w"), indent=2, default=float)
    print(ft_df[["label", "positives_test", "precision", "recall", "f1"]])
    print(json.dumps(summary["failure_type_overall"]))


if __name__ == "__main__":
    main()
