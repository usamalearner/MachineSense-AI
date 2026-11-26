import json
import numpy as np
import pandas as pd
from src.common import *
from src.predict import load_model, load_failure_models


def test_all_models_were_trained():
    res = pd.read_csv(MET_DIR / "model_comparison.csv")
    for m in ["Dummy baseline", "Logistic Regression", "Decision Tree", "Random Forest", "SVM (RBF)", "XGBoost", "LightGBM"]:
        assert m in set(res.model)


def test_models_beat_baseline_on_pr_auc():
    res = pd.read_csv(MET_DIR / "model_comparison.csv").set_index("model")
    base = res.loc["Dummy baseline", "test_pr_auc"]
    for m in res.index:
        if m != "Dummy baseline":
            assert res.loc[m, "test_pr_auc"] > base + 0.3


def test_saved_model_loads_and_predicts_valid_probabilities():
    model = load_model()
    X_te = pd.read_csv(ROOT / "data/processed/test.csv", index_col=0)
    p = model.predict_proba(X_te.drop(columns=[TARGET]))
    assert p.shape == (2000, 2)
    assert np.allclose(p.sum(1), 1) and (p >= 0).all() and (p <= 1).all()


def test_saved_model_reproduces_reported_metrics():
    from src.evaluate import binary_metrics
    s = json.load(open(MET_DIR / "summary.json"))
    X_te = pd.read_csv(ROOT / "data/processed/test.csv", index_col=0)
    m = binary_metrics(X_te[TARGET], load_model().predict_proba(X_te.drop(columns=[TARGET]))[:, 1], s["decision_threshold"])
    assert abs(m["f1"] - s["test_metrics_tuned_threshold"]["f1"]) < 1e-9
    assert abs(m["recall"] - s["test_metrics_tuned_threshold"]["recall"]) < 1e-9


def test_selected_model_chosen_without_test_set():
    s = json.load(open(MET_DIR / "summary.json"))
    res = pd.read_csv(MET_DIR / "model_comparison.csv")
    res = res[res.model != "Dummy baseline"].sort_values(["cv_pr_auc", "cv_f1"], ascending=False)
    assert s["selected_model"] == res.iloc[0].model


def test_failure_type_models_load():
    fm = load_failure_models()
    assert set(fm) == set(FAIL_TYPES)
