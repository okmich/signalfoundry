"""Fractional differentiation — López de Prado (2018), Advances in Financial Machine Learning, chapter 5.

The fixed-width window fracdiff (FFD, AFML §5.5.2) of a series x is the causal dot product

    x~[t] = sum_{k=0}^{L-1} w_k * x[t-k],    w_0 = 1,  w_k = -w_{k-1} * (d - k + 1) / k   (AFML §5.4.2)

The window L keeps every weight with |w_k| >= threshold (AFML Snippet 5.3, default 1e-5). For 0 < d < 1 the
kept weights sum to S_L = sum_k w_k > 0, so the output carries S_L times the level of x plus a slowly decaying weighted
sum of its recent changes — AFML p.83 calls it "a driftless blend of level plus noise". At d = 1 the weights are
{1, -1} and the output is the first difference (log returns when x is a log price).
"""
import warnings
from enum import StrEnum
from typing import Optional, Union

import numpy as np
import pandas as pd
from numba import njit
from statsmodels.tsa.stattools import adfuller

DEFAULT_THRESHOLD = 1e-5          # AFML Snippet 5.3
_MIN_ADF_OBS = 10


class AdfAutolag(StrEnum):
    """Lag-selection methods accepted by statsmodels' adfuller."""
    AIC = "AIC"
    BIC = "BIC"
    T_STAT = "t-stat"


@njit(cache=True)
def get_weights(d: float, window_size: int) -> np.ndarray:
    """Binomial weights w_0..w_{window_size-1} of (1 - B)^d, newest first (AFML §5.4.2)."""
    weights = np.ones(window_size)
    for k in range(1, window_size):
        weights[k] = -weights[k - 1] * (d - k + 1) / k
    return weights


@njit(cache=True)
def _ffd_window_size(d: float, threshold: float) -> int:
    weight = 1.0
    k = 1
    while True:
        weight = -weight * (d - k + 1) / k
        if abs(weight) < threshold:
            return k
        k += 1


def get_ffd_window_size(d: float, threshold: float = DEFAULT_THRESHOLD) -> int:
    """Number of weights FFD keeps: w_k is kept while |w_k| >= threshold (AFML §5.5.2, getWeights_FFD).

    w_0 = 1 is always kept, so d = 0 gives 1, and an integer d gives d + 1 (its weights end in exact zeros).
    """
    if d < 0:
        raise ValueError(f"d must be >= 0 for a threshold-derived window, got {d}")
    if threshold <= 0:
        raise ValueError(f"threshold must be > 0, got {threshold}")
    return int(_ffd_window_size(float(d), float(threshold)))


@njit(cache=True)
def _apply_frac_diff(series_array: np.ndarray, weights: np.ndarray, window_size: int) -> np.ndarray:
    """Apply fractional differentiation weights to a series."""
    n = len(series_array)
    result = np.empty(n)
    result[:window_size - 1] = np.nan
    for i in range(window_size - 1, n):
        acc = 0.0
        for j in range(window_size):
            acc += weights[j] * series_array[i - j]
        result[i] = acc
    return result


def fractional_differentiate_series(series: Union[pd.Series, np.ndarray], d: float = 0.5,
                                    window_size: Optional[int] = None,
                                    threshold: float = DEFAULT_THRESHOLD) -> tuple[np.ndarray, int]:
    """Fixed-width window fracdiff (FFD) of ``series`` with order ``d`` (AFML §5.5.2, Snippet 5.3).

    Parameters
    ----------
    series : pd.Series or np.ndarray
        Input values, oldest first. AFML applies FFD to log prices; pass ``np.log(close)`` so that d = 1 gives log
        returns.
    d : float
        Differentiation order.
    window_size : int, optional
        Number of weights L. When given it is used as is. When None it is derived from ``threshold`` and must not
        exceed the series length.
    threshold : float
        Smallest kept |w_k| when ``window_size`` is None.

    Returns
    -------
    (np.ndarray, int)
        The FFD series (same length as the input; the first L - 1 values are NaN, as is every value whose window
        touches a NaN) and the window size L used.
    """
    series_array = np.asarray(series, dtype=np.float64)
    if window_size is None:
        window_size = get_ffd_window_size(d, threshold)
        if window_size > len(series_array):
            raise ValueError(f"FFD window {window_size} (d={d}, threshold={threshold}) exceeds the series length "
                             f"{len(series_array)}")
    elif window_size < 1:
        raise ValueError(f"window_size must be >= 1, got {window_size}")

    weights = get_weights(d, window_size)
    result = _apply_frac_diff(series_array, weights, window_size)
    return result, window_size


def get_optimal_fractional_differentiation_order(series: Union[pd.Series, np.ndarray], max_d: float = 1.0,
                                                 min_d: float = 0.0, step: float = 0.05, adf_threshold: float = 0.05,
                                                 threshold: float = DEFAULT_THRESHOLD,
                                                 window_size: Optional[int] = None, adf_maxlag: Optional[int] = 1,
                                                 adf_autolag: Optional[AdfAutolag] = None) -> tuple:
    """Minimum d whose FFD passes the ADF test (AFML §5.6, Snippet 5.4 and the recipe in §5.7).

    For each d in ``[min_d, max_d]`` by ``step`` the series is fractionally differentiated (FFD) and tested with
    ``adfuller(maxlag=adf_maxlag, regression='c', autolag=adf_autolag)``; the defaults are AFML's (maxlag=1, no
    automatic lag search). The optimal d is the smallest one with an ADF p-value below ``adf_threshold`` (AFML: 5%);
    if none passes, ``max_d`` is returned with a warning.

    ADF is oversized on FFD output: the finite window leaves S_L times the input level in it (see the module
    docstring), yet in simulation ADF labels FFD of a pure random walk stationary in every run at d = 0.2
    (n = 100,000, threshold 1e-5). The selected d therefore depends on sample size, threshold and test settings, not
    only on the memory in the series — read it with the returned table.

    Parameters
    ----------
    series : pd.Series or np.ndarray
        Input values, oldest first (AFML: log prices).
    max_d, min_d, step : float
        The d grid, both ends included.
    adf_threshold : float
        ADF p-value cutoff.
    threshold : float
        FFD weight threshold, used for every d when ``window_size`` is None.
    window_size : int, optional
        A fixed FFD window for every d instead of the threshold rule.
    adf_maxlag : int, optional
        Passed to adfuller as ``maxlag``.
    adf_autolag : AdfAutolag, optional
        Passed to adfuller as ``autolag``; None tests exactly ``adf_maxlag`` lags.

    Returns
    -------
    tuple
        ``(optimal_d, optimal_window, differentiated_series, table)``. ``table`` is indexed by d with AFML's columns
        ``adfStat, pVal, lags, nObs, 95% conf, corr`` (corr: correlation between the input and its FFD) plus
        ``window_size`` and ``level_weight`` (S_L, the sum of the kept weights). A d whose window leaves
        ``_MIN_ADF_OBS`` or fewer valid values has NaN statistics and is never selected.
    """
    values = np.asarray(series, dtype=np.float64)
    d_values = np.round(np.arange(min_d, max_d + step / 2, step), 10)
    autolag = None if adf_autolag is None else str(adf_autolag)

    rows = []
    for d in d_values:
        window = window_size if window_size is not None else get_ffd_window_size(d, threshold)
        weights = get_weights(d, window)
        row = {"adfStat": np.nan, "pVal": np.nan, "lags": np.nan, "nObs": np.nan, "95% conf": np.nan, "corr": np.nan,
               "window_size": window, "level_weight": float(weights.sum())}
        if window <= len(values):
            diff_series = _apply_frac_diff(values, weights, window)
            valid = ~np.isnan(diff_series)
            if valid.sum() > _MIN_ADF_OBS:
                stat, p_value, lags, n_obs, critical = adfuller(diff_series[valid], maxlag=adf_maxlag,
                                                                regression="c", autolag=autolag)[:5]
                row.update({"adfStat": stat, "pVal": p_value, "lags": lags, "nObs": n_obs,
                            "95% conf": critical["5%"],
                            "corr": np.corrcoef(values[valid], diff_series[valid])[0, 1]})
        rows.append(row)
    table = pd.DataFrame(rows, index=pd.Index(d_values, name="d"))

    passing = table.index[table["pVal"] < adf_threshold]
    if len(passing):
        optimal_d = float(passing.min())
    else:
        optimal_d = float(d_values[-1])
        warnings.warn(f"no d in [{min_d}, {max_d}] gave an ADF p-value below {adf_threshold}; returning {optimal_d}",
                      stacklevel=2)

    optimal_window = int(table.loc[optimal_d, "window_size"])
    optimal_series = _apply_frac_diff(values, get_weights(optimal_d, optimal_window), optimal_window)
    return optimal_d, optimal_window, optimal_series, table


class FractionalDifferentiator:
    """Fractional differentiator with weight caching."""

    def __init__(self, window_size: int = 100):
        self.window_size = window_size
        self._weights_cache = {}

    def differentiate(self, series: Union[pd.Series, np.ndarray], d: float,
                      window_size: Optional[int] = None) -> np.ndarray:
        """Apply fractional differentiation with cached weights."""
        if window_size is None:
            window_size = self.window_size

        cache_key = (d, window_size)
        if cache_key not in self._weights_cache:
            self._weights_cache[cache_key] = get_weights(d, window_size)

        return _apply_frac_diff(np.asarray(series), self._weights_cache[cache_key], window_size)

    def clear_cache(self):
        """Clear the weights cache."""
        self._weights_cache.clear()
