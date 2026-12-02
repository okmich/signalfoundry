"""Units of the realized-volatility family, volatility_signature and volatility_ratio.

Annualized RV is the mean squared return per bar scaled to a year, so on a constant-volatility walk every window length
reads the same level, sigma * sqrt(bars_per_year). Unannualized RV is the window total sqrt(sum r**2). The ratio
features take windows in bars and compare per-bar levels, so they sit near 1 on a random walk.
"""
import numpy as np
import pandas as pd
import pytest

from okmich_quant_features.volatility import (core_volatility_features, realized_volatility,
                                              realized_volatility_for_windows,
                                              realized_volatility_with_bipower_jump_variations,
                                              realized_volatility_window_with_bipower_jump_variations,
                                              volatility_ratio, volatility_signature)

SIGMA = 3e-4
BARS = 20_000
MU1_SQ = 2.0 / np.pi


def _bars_per_year(freq_minutes: int) -> float:
    return 252 * 24 * 60 / freq_minutes


def _walk(n: int = BARS, freq: str = "5min", seed: int = 11) -> pd.Series:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2024-01-01", periods=n, freq=freq)
    return pd.Series(100 * np.exp(np.cumsum(rng.normal(0, SIGMA, n))), index=idx)


def _ohlc(n: int = 6_000, sub: int = 200, freq: str = "5min", seed: int = 5) -> pd.DataFrame:
    """Bars from a finely sampled walk, so the high-low range is close to the continuous-path range."""
    rng = np.random.default_rng(seed)
    path = np.log(100) + np.cumsum(rng.normal(0, SIGMA / np.sqrt(sub), n * sub)).reshape(n, sub)
    close = path[:, -1]
    open_ = np.r_[np.log(100), close[:-1]]
    high = np.maximum(path.max(axis=1), open_)
    low = np.minimum(path.min(axis=1), open_)
    idx = pd.date_range("2024-01-01", periods=n, freq=freq)
    return pd.DataFrame({"open": np.exp(open_), "high": np.exp(high), "low": np.exp(low), "close": np.exp(close),
                         "tick_volume": 1.0}, index=idx)


def _rv_single(close, window, **kw):
    return realized_volatility(close, window, **kw)


def _rv_multi(close, window, **kw):
    return realized_volatility_for_windows(close, windows=[window], **kw)[f"rv_{window}"]


def _bpv_single(close, window, **kw):
    return realized_volatility_with_bipower_jump_variations(close, window, **kw)[0]


def _bpv_multi(close, window, **kw):
    return realized_volatility_window_with_bipower_jump_variations(close, windows=[window], **kw)[f"rv_{window}"]


RV_ENTRY_POINTS = [_rv_single, _rv_multi, _bpv_single, _bpv_multi]


class TestAnnualizedLevel:

    @pytest.mark.parametrize("entry", RV_ENTRY_POINTS, ids=lambda f: f.__name__)
    @pytest.mark.parametrize("window", [5, 60, 180, 360])
    def test_level_does_not_depend_on_window(self, entry, window):
        """Constant sigma: annualized RV = sigma * sqrt(bars_per_year) at every window, one return included."""
        rv = entry(_walk(), window).dropna()
        level = np.sqrt((rv ** 2).mean())
        assert level == pytest.approx(SIGMA * np.sqrt(_bars_per_year(5)), rel=0.03)

    @pytest.mark.parametrize("window", [60, 360])
    def test_bipower_and_jump_levels(self, window):
        out = realized_volatility_window_with_bipower_jump_variations(_walk(), windows=[window]).dropna()
        target = SIGMA * np.sqrt(_bars_per_year(5))
        assert np.sqrt((out[f"bpv_{window}"] ** 2).mean()) == pytest.approx(target, rel=0.03)
        assert (out[f"jv_{window}"] / out[f"rv_{window}"]).median() < 0.1

    def test_frequency_sets_bars_per_year(self):
        """The same returns stamped 15 minutes apart annualize with a third of the bars per year."""
        close5 = _walk(4_000)
        close15 = pd.Series(close5.to_numpy(), index=pd.date_range("2024-01-01", periods=4_000, freq="15min"))
        rv5 = realized_volatility(close5, 60, freq_minutes=5)
        rv15 = realized_volatility(close15, 180, freq_minutes=15)
        np.testing.assert_allclose(rv15.to_numpy(), rv5.to_numpy() / np.sqrt(3), rtol=1e-12, equal_nan=True)

    def test_reset_daily_keeps_the_level(self):
        close = _walk()
        rv = realized_volatility(close, 120, reset_daily=True).dropna()
        assert np.sqrt((rv ** 2).mean()) == pytest.approx(SIGMA * np.sqrt(_bars_per_year(5)), rel=0.03)


class TestWindowArithmetic:

    def test_unannualized_is_the_window_total(self):
        close = _walk(3_000)
        r2 = np.log(close).diff() ** 2
        expected = np.sqrt(r2.rolling("60min").apply(np.sum, raw=True))
        got = realized_volatility(close, 60, annualize=False)
        pd.testing.assert_series_equal(got, expected, check_names=False)

    @pytest.mark.parametrize("entry", RV_ENTRY_POINTS, ids=lambda f: f.__name__)
    def test_annualized_divides_by_returns_in_window(self, entry):
        """annualized = total * sqrt(bars_per_year / n), n = returns in the window (a gap shortens it)."""
        close = _walk(3_000)
        close = close.drop(close.index[1_000:1_030])          # a 2.5 hour gap
        n = np.log(close).diff().dropna().rolling("60min").count()
        total = entry(close, 60, annualize=False)
        annual = entry(close, 60)
        both = pd.concat([total, annual, n], axis=1, keys=["total", "annual", "n"]).dropna()
        expected = both["total"] * np.sqrt(_bars_per_year(5) / both["n"])
        np.testing.assert_allclose(both["annual"], expected, rtol=1e-12)
        after_gap = close.index[1_000]
        assert both.loc[after_gap, "n"] == 1
        r = np.log(close.iloc[1_000] / close.iloc[999])
        assert both.loc[after_gap, "annual"] == pytest.approx(abs(r) * np.sqrt(_bars_per_year(5)), rel=1e-12)

    def test_bipower_counts_only_valid_returns(self):
        """A missing price removes two returns; RV and BPV divide by the returns and products that remain."""
        close = _walk(500)
        close.iloc[200] = np.nan
        out = realized_volatility_window_with_bipower_jump_variations(close, windows=[60])
        r = np.log(close).diff().dropna()
        at = close.index[205]
        in_window = r[(r.index > at - pd.Timedelta("60min")) & (r.index <= at)]
        assert len(in_window) == 10
        bpy = _bars_per_year(5)
        assert out.loc[at, "rv_60"] == pytest.approx(np.sqrt((in_window ** 2).sum() / 10 * bpy), rel=1e-12)
        abs_r = r.abs()
        products = (abs_r * abs_r.shift(1))[in_window.index[1:]]          # both returns of a product in the window
        assert len(products) == 9
        expected_bpv = np.sqrt(products.sum() / MU1_SQ / len(products) * bpy)
        assert out.loc[at, "bpv_60"] == pytest.approx(expected_bpv, rel=1e-12)

    def test_plain_rv_window_with_a_missing_return_is_nan(self):
        close = _walk(500)
        close.iloc[200] = np.nan
        rv = realized_volatility(close, 60)
        assert rv.iloc[200:213].isna().all()
        assert np.isfinite(rv.iloc[213])

    @pytest.mark.parametrize("annualize", [True, False])
    def test_jump_identity_holds_in_both_units(self, annualize):
        out = realized_volatility_window_with_bipower_jump_variations(_walk(3_000), windows=[60],
                                                                      annualize=annualize).dropna()
        expected = np.sqrt(np.maximum(0, out["rv_60"] ** 2 - out["bpv_60"] ** 2))
        np.testing.assert_allclose(out["jv_60"], expected, rtol=1e-10, atol=1e-15)


class TestVolatilitySignature:

    def test_windows_are_bars(self):
        close = _walk(3_000)
        expected = realized_volatility(close, 60) / (realized_volatility(close, 360) + 1e-09)
        pd.testing.assert_series_equal(volatility_signature(close, 12, 72, freq_minutes=5), expected,
                                       check_names=False)

    def test_about_one_when_volatility_is_flat(self):
        assert volatility_signature(_walk(), 12, 72).median() == pytest.approx(1.0, abs=0.05)


class TestVolatilityRatio:

    @pytest.mark.parametrize("window", [12, 48])
    def test_about_one_on_a_finely_sampled_walk(self, window):
        bars = _ohlc()
        ratio = volatility_ratio(bars["high"], bars["low"], bars["close"], window=window).dropna()
        assert 0.85 < ratio.median() < 1.05

    @pytest.mark.parametrize("window", [1, 20])
    def test_legs_are_per_bar_on_the_same_bars(self, window):
        bars = _ohlc(1_000)
        park = np.sqrt((np.log(bars["high"] / bars["low"]) ** 2 / (4 * np.log(2))).rolling(window).mean())
        rms = np.sqrt((np.log(bars["close"]).diff() ** 2).rolling(window).mean())
        got = volatility_ratio(bars["high"], bars["low"], bars["close"], window=window)
        expected = park / (rms + 1e-12)
        np.testing.assert_allclose(got.iloc[window + 1:], expected.iloc[window + 1:], rtol=1e-9)

    def test_does_not_depend_on_bar_length(self):
        bars5 = _ohlc(1_000)
        bars15 = bars5.set_axis(pd.date_range("2024-01-01", periods=1_000, freq="15min"))
        r5 = volatility_ratio(bars5["high"], bars5["low"], bars5["close"], window=20, freq_minutes=5)
        r15 = volatility_ratio(bars15["high"], bars15["low"], bars15["close"], window=20, freq_minutes=15)
        np.testing.assert_allclose(r15.to_numpy(), r5.to_numpy(), rtol=1e-10, equal_nan=True)


class TestCoreVolatilityFeatures:

    def test_realized_columns_are_on_one_scale(self):
        out = core_volatility_features(_ohlc(), window=20, long_window=40).dropna()
        assert out["rv_200"].median() == pytest.approx(out["rv_100"].median(), rel=0.03)
        assert out["vol_signature"].median() == pytest.approx(1.0, abs=0.05)
        assert 0.85 < out["vol_ratio"].median() < 1.05

    def test_signature_is_the_ratio_of_its_rv_columns(self):
        out = core_volatility_features(_ohlc(1_000), window=20, long_window=40, rv_windows=[60, 300])
        pd.testing.assert_series_equal(out["vol_signature"], out["rv_60"] / (out["rv_300"] + 1e-09),
                                       check_names=False)
