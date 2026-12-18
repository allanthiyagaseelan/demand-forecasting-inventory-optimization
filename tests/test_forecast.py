import numpy as np
import pandas as pd

from inventory_opt.forecast import LAGS, build_features, seasonal_naive, shift_cols, wrmsse


def test_shift_cols_moves_right_and_pads_nan():
    M = np.arange(10, dtype=float).reshape(2, 5)
    out = shift_cols(M, 2)
    assert np.isnan(out[:, :2]).all()
    assert np.array_equal(out[:, 2:], M[:, :3])


def test_seasonal_naive_repeats_last_week():
    S = np.tile(np.arange(7, dtype=float), (3, 4))  # 3 series, 28 days of a weekly pattern
    pred = seasonal_naive(S, cutoff=21, h=10)
    assert pred.shape == (3, 10)
    assert np.array_equal(pred[:, :7], S[:, 14:21])
    assert np.array_equal(pred[:, 7:], S[:, 14:17])


def test_wrmsse_zero_for_perfect_forecast_and_scale_free():
    rng = np.random.default_rng(0)
    S = rng.poisson(3, (5, 120)).astype(float)
    P = np.full_like(S, 2.0)
    actual = S[:, 92:]
    assert wrmsse(S, P, 92, actual, actual) == 0.0
    bad = wrmsse(S, P, 92, actual, actual + 1)
    assert bad > 0
    assert np.isclose(wrmsse(S * 10, P, 92, actual * 10, actual * 10 + 10), bad)  # scale-free


def test_features_never_look_less_than_28_days_back():
    """Direct 28-day forecasting is only leak-free if every demand feature uses lags >= 28."""
    assert min(LAGS) >= 28
    T = 200
    S = np.zeros((1, T), dtype=np.float32)
    S[0, 150] = 100.0  # a spike on day 150
    ids = pd.DataFrame({"item_id": ["A"], "dept_id": ["D"], "cat_id": ["C"], "store_id": ["CA_1"], "state_id": ["CA"]})
    cal = pd.DataFrame({
        "date": pd.date_range("2016-01-01", periods=T).strftime("%Y-%m-%d"),
        "wday": 1, "month": 1, "event_name_1": None, "event_type_1": None,
        "snap_CA": 0, "snap_TX": 0, "snap_WI": 0,
    })
    F = build_features(ids, S, np.ones_like(S), cal)
    for name, M in F.items():
        if name.startswith(("lag_", "roll_")):
            assert np.nan_to_num(M[0, 150:178]).sum() == 0, f"{name} sees the spike within 28 days"
