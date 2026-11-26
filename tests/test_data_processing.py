import numpy as np
from src.common import *


def test_dataset_shape_and_columns():
    df = load_raw()
    assert df.shape == (10000, 14)
    for c in BASE_NUM + [TARGET, "Type"] + FAIL_TYPES:
        assert c in df.columns


def test_no_missing_and_valid_labels():
    df = load_raw()
    assert df.isna().sum().sum() == 0
    assert set(df[TARGET].unique()) == {0, 1}
    assert set(df["Type"].unique()) == {"L", "M", "H"}
    assert df[TARGET].sum() == 339


def test_split_is_stratified_and_leak_free():
    df = load_raw()
    X_tr, X_te, y_tr, y_te = split_data(df)
    assert len(X_tr) == 8000 and len(X_te) == 2000
    assert abs(y_tr.mean() - y_te.mean()) < 0.002
    assert not set(X_tr.index) & set(X_te.index)
    banned = set(DROP + [TARGET] + FAIL_TYPES)
    assert not banned & set(X_tr.columns)


def test_preprocessor_fits_on_train_only():
    df = load_raw()
    X_tr, X_te, _, _ = split_data(df)
    prep = make_preprocessor().fit(X_tr)
    out = prep.transform(X_tr)
    assert out.shape == (8000, 11)
    assert np.allclose(out[:, :8].mean(0), 0, atol=1e-6)      # scaled with train statistics
    assert not np.allclose(prep.transform(X_te)[:, :8].mean(0), 0, atol=1e-6)  # test not re-centred
    assert len(feature_names(prep)) == 11
