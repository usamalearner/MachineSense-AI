import pytest
from src import predict as P
from src.common import *


def test_valid_prediction():
    row = P.make_row("M", 300.0, 310.0, 1500, 40.0, 100)
    r = P.predict_failure(P.load_model(), row, P.load_summary()["decision_threshold"])
    assert 0 <= r["probability"] <= 1 and r["predicted_class"] in (0, 1)
    assert r["risk"] in ("Low", "Moderate", "High", "Very high")


def test_risky_input_scores_higher_than_safe_input():
    m, thr = P.load_model(), P.load_summary()["decision_threshold"]
    safe = P.predict_failure(m, P.make_row("M", 300.0, 310.0, 1550, 38.0, 60), thr)["probability"]
    risky = P.predict_failure(m, P.make_row("L", 300.0, 310.0, 1300, 62.0, 215), thr)["probability"]
    assert risky > safe + 0.5


@pytest.mark.parametrize("bad", [("X", 300, 310, 1500, 40, 100), ("L", 300, 310, 0, 40, 100),
                                 ("L", 300, 310, 1500, -1, 100), ("L", 300, 310, 1500, 40, -5),
                                 ("L", float("nan"), 310, 1500, 40, 100)])
def test_invalid_inputs_rejected(bad):
    with pytest.raises(ValueError):
        P.make_row(*bad)


def test_boundary_inputs_work_and_warn():
    m, thr = P.load_model(), P.load_summary()["decision_threshold"]
    row = P.make_row("H", 295.0, 305.0, 1100, 3.0, 0)
    assert 0 <= P.predict_failure(m, row, thr)["probability"] <= 1
    extreme = P.make_row("L", 400, 420, 9000, 250, 900)
    assert P.input_warnings(extreme)
    assert 0 <= P.predict_failure(m, extreme, thr)["probability"] <= 1


def test_failure_type_probabilities():
    out = P.predict_failure_types(P.load_failure_models(), P.make_row("L", 300, 310, 1400, 55, 215))
    assert set(out) == set(FAIL_TYPES)
    assert all(0 <= v["probability"] <= 1 for v in out.values())


def test_risk_bands():
    assert P.risk_category(0.05, 0.48) == "Low"
    assert P.risk_category(0.3, 0.48) == "Moderate"
    assert P.risk_category(0.6, 0.48) == "High"
    assert P.risk_category(0.95, 0.48) == "Very high"
