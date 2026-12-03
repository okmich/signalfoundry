from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from scipy.special import binom

from okmich_quant_features.fractional_diff import (
    AdfAutolag,
    DEFAULT_THRESHOLD,
    FractionalDifferentiator,
    fractional_differentiate_series,
    get_ffd_window_size,
    get_optimal_fractional_differentiation_order,
    get_weights,
)


def _afml_weights_ffd(d: float, thres: float) -> np.ndarray:
    """AFML Snippet 5.3 getWeights_FFD, written independently: keep w_k while |w_k| >= thres (newest first)."""
    w, k = [1.0], 1
    while True:
        w_ = -w[-1] / k * (d - k + 1)
        if abs(w_) < thres:
            break
        w.append(w_)
        k += 1
    return np.array(w)


def _afml_frac_diff_ffd(x: np.ndarray, d: float, thres: float) -> np.ndarray:
    """AFML Snippet 5.3 fracDiff_FFD on a NaN-free array: out[t] = w . x[t-width .. t] for t >= width."""
    w = _afml_weights_ffd(d, thres)
    width = len(w) - 1
    out = np.full(len(x), np.nan)
    for t in range(width, len(x)):
        out[t] = np.dot(w[::-1], x[t - width:t + 1])
    return out


def _adf_result(p_value: float) -> tuple:
    """Shape of statsmodels' adfuller(..., autolag=None) result."""
    return -3.0, p_value, 1, 1000, {"1%": -3.43, "5%": -2.86, "10%": -2.57}


@pytest.fixture
def random_walk():
    return pd.Series(np.cumsum(np.random.default_rng(42).standard_normal(5000)) * 0.001 + np.log(1.1))


class TestGetWeights:

    def test_matches_binomial_closed_form(self):
        for d in [0.0, 0.09, 0.36, 0.5, 1.0, 1.5]:
            expected = np.array([(-1) ** k * binom(d, k) for k in range(500)])
            np.testing.assert_allclose(get_weights(d, 500), expected, atol=1e-14)

    def test_d_zero_is_identity(self):
        np.testing.assert_array_almost_equal(get_weights(0.0, 5), [1.0, 0.0, 0.0, 0.0, 0.0])

    def test_d_one_is_first_difference(self):
        np.testing.assert_array_almost_equal(get_weights(1.0, 5), [1.0, -1.0, 0.0, 0.0, 0.0])

    def test_negative_d(self):
        weights = get_weights(-0.5, 4)
        assert weights[1] == 0.5
        assert weights[2] == 0.375


class TestGetFfdWindowSize:

    @pytest.mark.parametrize("d", [0.01, 0.09, 0.2, 0.36, 0.5, 0.58, 0.9, 1.5])
    @pytest.mark.parametrize("thres", [1e-2, 1e-4, 1e-5])
    def test_matches_afml_getweights_ffd(self, d, thres):
        assert get_ffd_window_size(d, thres) == len(_afml_weights_ffd(d, thres))

    def test_integer_d_keeps_d_plus_one_weights(self):
        assert get_ffd_window_size(0.0) == 1
        assert get_ffd_window_size(1.0) == 2
        assert get_ffd_window_size(2.0) == 3

    def test_window_depends_only_on_d_and_threshold(self):
        assert get_ffd_window_size(0.36, 1e-5) == get_ffd_window_size(0.36, 1e-5) == 1746

    def test_smaller_threshold_gives_longer_window(self):
        assert get_ffd_window_size(0.5, 1e-6) > get_ffd_window_size(0.5, 1e-5) > get_ffd_window_size(0.5, 1e-3)

    def test_rejects_negative_d_and_non_positive_threshold(self):
        with pytest.raises(ValueError):
            get_ffd_window_size(-0.5)
        with pytest.raises(ValueError):
            get_ffd_window_size(0.5, 0.0)


class TestFractionalDifferentiateSeries:

    @pytest.mark.parametrize("d", [0.1, 0.36, 0.5, 0.9])
    def test_matches_afml_snippet_5_3(self, random_walk, d):
        result, window = fractional_differentiate_series(random_walk, d=d, threshold=1e-4)
        expected = _afml_frac_diff_ffd(random_walk.to_numpy(), d, 1e-4)
        assert window == get_ffd_window_size(d, 1e-4)
        np.testing.assert_array_equal(np.isnan(result), np.isnan(expected))
        np.testing.assert_allclose(result[window - 1:], expected[window - 1:], rtol=0, atol=1e-12)

    def test_default_threshold_is_afml(self, random_walk):
        _, window = fractional_differentiate_series(random_walk, d=0.5)
        assert window == get_ffd_window_size(0.5, DEFAULT_THRESHOLD) == get_ffd_window_size(0.5, 1e-5)

    def test_auto_window_does_not_depend_on_the_last_value(self, random_walk):
        _, w1 = fractional_differentiate_series(random_walk, d=0.6)
        _, w2 = fractional_differentiate_series(random_walk.iloc[:-1], d=0.6)
        assert w1 == w2

    def test_auto_window_longer_than_series_raises(self):
        with pytest.raises(ValueError, match="exceeds the series length"):
            fractional_differentiate_series(np.arange(100.0), d=0.5)

    def test_explicit_window_matches_direct_dot_product(self, random_walk):
        x = random_walk.to_numpy()
        for d, window in [(0.36, 100), (0.2, 1000)]:
            result, used = fractional_differentiate_series(x, d=d, window_size=window)
            w = get_weights(d, window)
            expected = pd.Series(x).rolling(window).apply(lambda a: np.dot(w, a[::-1]), raw=True).to_numpy()
            assert used == window
            np.testing.assert_allclose(result, expected, rtol=0, atol=1e-14, equal_nan=True)

    @pytest.mark.parametrize("window", [0, -1])
    def test_explicit_window_below_one_raises(self, window):
        with pytest.raises(ValueError, match="window_size must be >= 1"):
            fractional_differentiate_series(np.arange(10.0), d=0.5, window_size=window)

    def test_first_valid_index_is_window_minus_one(self):
        series = pd.Series(np.arange(1.0, 201.0))
        for window in [5, 10, 20, 50]:
            result, _ = fractional_differentiate_series(series, d=0.5, window_size=window)
            assert np.isnan(result[window - 2])
            assert not np.isnan(result[window - 1])

    def test_d_zero_returns_the_input(self, random_walk):
        result, window = fractional_differentiate_series(random_walk, d=0.0)
        assert window == 1
        np.testing.assert_array_equal(result, random_walk.to_numpy())

    def test_d_one_on_log_prices_is_log_returns(self, random_walk):
        result, window = fractional_differentiate_series(random_walk, d=1.0)
        assert window == 2
        np.testing.assert_allclose(result[1:], np.diff(random_walk.to_numpy()), rtol=0, atol=1e-15)

    def test_output_is_level_plus_weighted_changes(self, random_walk):
        """FFD_t = S_L * x_t + sum_{j=0}^{L-2} (S_{j+1} - S_L) * (x_{t-j} - x_{t-j-1})."""
        x = random_walk.to_numpy()
        d, window = 0.3, 100
        result, _ = fractional_differentiate_series(x, d=d, window_size=window)
        partial = np.cumsum(get_weights(d, window))
        t = 3000
        changes = sum((partial[j] - partial[-1]) * (x[t - j] - x[t - j - 1]) for j in range(window - 1))
        assert result[t] == pytest.approx(partial[-1] * x[t] + changes, abs=1e-12)

    def test_constant_series_gives_level_weight_times_constant(self):
        result, window = fractional_differentiate_series(np.full(50, 5.0), d=0.5, window_size=10)
        np.testing.assert_allclose(result[window - 1:], 5.0 * get_weights(0.5, 10).sum())

    def test_nan_input_poisons_only_the_windows_that_touch_it(self):
        x = np.arange(1.0, 21.0)
        x[10] = np.nan
        result, window = fractional_differentiate_series(x, d=0.5, window_size=3)
        assert np.all(np.isnan(result[10:13]))
        assert not np.any(np.isnan(result[2:10]))
        assert not np.any(np.isnan(result[13:]))

    def test_integer_input_is_accepted(self):
        result, _ = fractional_differentiate_series(np.arange(1, 11), d=0.5, window_size=3)
        assert result.dtype == np.float64 and len(result) == 10


class TestGetOptimalFractionalDifferentiationOrder:

    def test_returns_minimum_passing_d(self, random_walk):
        p_values = iter([0.5, 0.2, 0.04, 0.5, 0.01, 0.001])
        fake_adf = lambda *args, **kwargs: _adf_result(next(p_values))  # noqa: E731
        with patch("okmich_quant_features.fractional_diff.adfuller", side_effect=fake_adf):
            optimal_d, window, series, table = get_optimal_fractional_differentiation_order(
                random_walk, min_d=0.0, max_d=1.0, step=0.2, threshold=1e-3)
        assert optimal_d == 0.4
        assert window == get_ffd_window_size(0.4, 1e-3)
        np.testing.assert_array_equal(series, fractional_differentiate_series(random_walk, d=0.4, threshold=1e-3)[0])
        assert list(table.index) == [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]

    def test_adf_is_called_with_afml_settings_by_default(self, random_walk):
        with patch("okmich_quant_features.fractional_diff.adfuller", return_value=_adf_result(0.001)) as adf:
            get_optimal_fractional_differentiation_order(random_walk, min_d=0.5, max_d=0.5, threshold=1e-3)
        assert adf.call_args.kwargs == {"maxlag": 1, "regression": "c", "autolag": None}

    def test_adf_autolag_is_forwarded_as_a_plain_string(self, random_walk):
        with patch("okmich_quant_features.fractional_diff.adfuller",
                   return_value=_adf_result(0.001) + (0.0,)) as adf:
            get_optimal_fractional_differentiation_order(random_walk, min_d=0.5, max_d=0.5, threshold=1e-3,
                                                         adf_maxlag=None, adf_autolag=AdfAutolag.AIC)
        assert adf.call_args.kwargs["autolag"] == "AIC" and type(adf.call_args.kwargs["autolag"]) is str

    def test_table_has_afml_columns_and_window_diagnostics(self, random_walk):
        _, _, _, table = get_optimal_fractional_differentiation_order(random_walk, min_d=0.0, max_d=1.0, step=0.25,
                                                                      threshold=1e-3)
        assert list(table.columns) == ["adfStat", "pVal", "lags", "nObs", "95% conf", "corr", "window_size",
                                       "level_weight"]
        assert table.index.name == "d"
        for d, row in table.iterrows():
            window = get_ffd_window_size(d, 1e-3)
            assert row["window_size"] == window
            assert row["level_weight"] == pytest.approx(get_weights(d, window).sum())
        assert table.loc[0.0, "corr"] == pytest.approx(1.0)
        assert table.loc[0.0, "pVal"] > 0.05            # a random walk fails ADF at d = 0
        assert table.loc[1.0, "pVal"] < 0.01            # its first difference passes

    def test_grid_does_not_overshoot_max_d(self, random_walk):
        _, _, _, table = get_optimal_fractional_differentiation_order(random_walk, min_d=1.0, max_d=1.3, step=0.1,
                                                                      threshold=1e-3)
        assert list(table.index) == [1.0, 1.1, 1.2, 1.3]

    def test_fixed_window_is_used_for_every_d(self, random_walk):
        _, window, _, table = get_optimal_fractional_differentiation_order(random_walk, step=0.25, window_size=50)
        assert window == 50
        assert (table["window_size"] == 50).all()

    def test_d_with_too_few_observations_is_never_selected(self):
        series = np.cumsum(np.random.default_rng(3).standard_normal(300))
        with patch("okmich_quant_features.fractional_diff.adfuller", return_value=_adf_result(0.001)):
            optimal_d, window, _, table = get_optimal_fractional_differentiation_order(series, min_d=0.1, max_d=1.0,
                                                                                       step=0.1)
        too_long = table["window_size"] > len(series) - 10
        assert too_long.any()
        assert table.loc[too_long, "pVal"].isna().all()
        assert window <= len(series) - 10
        assert optimal_d == table.index[~too_long].min()

    def test_no_passing_d_warns_and_returns_max_d(self, random_walk):
        with patch("okmich_quant_features.fractional_diff.adfuller", return_value=_adf_result(0.5)):
            with pytest.warns(UserWarning, match="no d in"):
                optimal_d, window, _, _ = get_optimal_fractional_differentiation_order(random_walk, step=0.5,
                                                                                       threshold=1e-3)
        assert optimal_d == 1.0
        assert window == 2

    def test_real_adf_on_random_walk_is_consistent(self, random_walk):
        optimal_d, window, series, table = get_optimal_fractional_differentiation_order(random_walk, step=0.1,
                                                                                        threshold=1e-3)
        assert table.loc[optimal_d, "pVal"] < 0.05
        assert (table.loc[table.index < optimal_d, "pVal"] >= 0.05).all()
        ref_series, ref_window = fractional_differentiate_series(random_walk, d=optimal_d, threshold=1e-3)
        assert window == ref_window
        np.testing.assert_array_equal(series, ref_series)


class TestFractionalDifferentiator:

    @pytest.fixture
    def differentiator(self):
        return FractionalDifferentiator(window_size=50)

    @pytest.fixture
    def sample_data(self):
        return pd.Series(np.cumsum(np.random.default_rng(42).standard_normal(100)) + 100)

    def test_matches_function_with_same_window(self, differentiator, sample_data):
        expected, _ = fractional_differentiate_series(sample_data, d=0.5, window_size=50)
        np.testing.assert_array_equal(differentiator.differentiate(sample_data, d=0.5), expected)

    def test_custom_window(self, differentiator, sample_data):
        result = differentiator.differentiate(sample_data, d=0.5, window_size=30)
        assert np.all(np.isnan(result[:29]))
        assert not np.isnan(result[29])

    def test_cache(self, differentiator, sample_data):
        first = differentiator.differentiate(sample_data, d=0.5)
        second = differentiator.differentiate(sample_data, d=0.5)
        differentiator.differentiate(sample_data, d=0.7)
        np.testing.assert_array_equal(first, second)
        assert len(differentiator._weights_cache) == 2
        differentiator.clear_cache()
        assert len(differentiator._weights_cache) == 0
