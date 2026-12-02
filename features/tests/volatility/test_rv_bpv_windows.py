"""The trailing-window realised measures against a plain per-window computation: RV over the returns inside the
window (NaN when one is missing), and BPV over the products whose two returns both lie inside the window."""
import numpy as np
import pandas as pd

from okmich_quant_features.volatility import realized_volatility, realized_volatility_with_bipower_jump_variations

MU1_SQ = 2.0 / np.pi


def _close(returns: np.ndarray, index: pd.DatetimeIndex) -> pd.Series:
    return pd.Series(100 * np.exp(np.cumsum(returns)), index=index)


def test_bipower_ignores_the_return_before_the_window():
    """A large return just before a 15-minute window must not enter that window's BPV through its product."""
    idx = pd.date_range("2025-01-06", periods=40, freq="5min")
    r = np.full(40, 1e-4)
    r[20] = 5e-2                                                         # just before the window ending at row 23
    rv, bpv, _ = realized_volatility_with_bipower_jump_variations(_close(r, idx), window=15, annualize=False)
    close = _close(r, idx)
    returns = np.log(close / close.shift(1)).dropna()                  # the function's returns
    t = idx[23]
    inside = returns[(returns.index > t - pd.Timedelta("15min")) & (returns.index <= t)].to_numpy()
    n = len(inside)
    expected = np.sqrt(np.sum(np.abs(inside[1:]) * np.abs(inside[:-1])) / MU1_SQ * n / (n - 1))
    np.testing.assert_allclose(bpv[t], expected, rtol=1e-12)
    np.testing.assert_allclose(rv[t], np.sqrt(np.sum(inside ** 2)), rtol=1e-12)
    assert bpv[t] < 1e-3                                                 # the jump stays out


def test_rolling_rv_equals_the_per_window_sum_with_gaps_and_missing_prices():
    rng = np.random.default_rng(11)
    idx = pd.date_range("2025-01-06", periods=3000, freq="5min")
    idx = idx[rng.random(len(idx)) > 0.05]
    close = _close(rng.normal(0, 3e-4, len(idx)), idx)
    close.iloc[rng.choice(len(close), 20, replace=False)] = np.nan
    returns = np.log(close / close.shift(1))
    for annualize, per_year in ((False, None), (True, 252 * 24 * 12)):
        got = realized_volatility(close, window=60, annualize=annualize)
        for t in idx[::97]:
            x = returns[(returns.index > t - pd.Timedelta("60min")) & (returns.index <= t)].to_numpy()
            want = np.sqrt(np.sum(x ** 2)) if per_year is None else np.sqrt(np.sum(x ** 2) / len(x) * per_year)
            if np.isnan(want):
                assert np.isnan(got[t])
            else:
                np.testing.assert_allclose(got[t], want, rtol=1e-12)
