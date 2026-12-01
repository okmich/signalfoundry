"""F1, HAR seasonal: the clock's expected variance times HAR on deseasonalised RV, one OLS per horizon.

Inputs at t: ln RV*_t, ln mean RV* over the last day and over the last week (``bars_per_day`` and ``bars_per_week``
kept bars), each floored at the training 0.5% quantile of positive RV*. Target: ln(V_{t,h} / S_{t,h}), floored, where
V_{t,h} is the RV summed over the next h kept bars. Forecast: V̂_{t,h} = S_{t,h} · exp(x_t′β) · smear, with the
Duan smear mean(exp(residual)) on the training rows.
"""
from __future__ import annotations

import enum
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np
import pandas as pd

from okmich_quant_ml.volatility.errors import PanelError
from okmich_quant_ml.volatility.instruments import Instrument
from okmich_quant_ml.volatility.profile import SeasonalProfile, frozen_array
from okmich_quant_ml.volatility.schedule import HOUR, train_start

FLOOR_Q = 0.005
MIN_TRAIN_WEEKS = 4                  # fewer training bars than this many weeks: no fit for the symbol at this anchor
MIN_ROWS_WEEKS = 2                   # usable regression rows and positive-RV hours a fit needs, in weeks of bars
HAR_COLUMNS = ("har_h", "har_d", "har_w")


class Horizon(enum.StrEnum):
    H1 = "h1"
    H4 = "h4"
    DAY = "day"

    def bars(self, instrument: Instrument) -> int:
        return {Horizon.H1: 1, Horizon.H4: 4, Horizon.DAY: instrument.bars_per_day}[self]


def trailing_mean(values: np.ndarray, w: int) -> np.ndarray:
    """Mean of values[t-w+1 .. t], NaN for the first w-1 rows; each window is summed on its own, so the value at t does
    not depend on where the array starts."""
    out = np.full(len(values), np.nan)
    if len(values) >= w:
        out[w - 1:] = np.lib.stride_tricks.sliding_window_view(values, w).mean(axis=1)
    return out


def har_features(rv: np.ndarray, instrument: Instrument, floor: float) -> np.ndarray:
    """Columns ``HAR_COLUMNS``: ln of the last bar's value and of its mean over the last day and the last week (rows
    <= t only), each floored at ``floor``."""
    rv = np.asarray(rv, dtype=np.float64)
    day = trailing_mean(rv, instrument.bars_per_day)
    week = trailing_mean(rv, instrument.bars_per_week)
    return np.log(np.maximum(np.c_[rv, day, week], floor))


def forward_sum(values: pd.Series, h: int) -> pd.Series:
    """Sum of values[t+1 .. t+h]; NaN where fewer than h rows remain."""
    rev = values.iloc[::-1].rolling(h, min_periods=h).sum().iloc[::-1]
    return rev.shift(-1)


def ols_smear(x: np.ndarray, y: np.ndarray, min_rows: int = 1) -> tuple[np.ndarray, float]:
    """OLS coefficients with intercept on the finite rows, and the Duan smear mean(exp(residual)). Raises
    ``PanelError`` with fewer than ``min_rows`` finite rows or a rank-deficient design."""
    ok = np.isfinite(y) & np.isfinite(x).all(axis=1)
    design = np.c_[np.ones(ok.sum()), x[ok]]
    if ok.sum() < max(min_rows, design.shape[1]) or np.linalg.matrix_rank(design) < design.shape[1]:
        raise PanelError(f"{ok.sum()} usable regression rows (need {min_rows}) or inputs without variation")
    beta, *_ = np.linalg.lstsq(design, y[ok], rcond=None)
    resid = y[ok] - design @ beta
    return beta, float(np.mean(np.exp(resid)))


def predict_linear(beta: np.ndarray, x: np.ndarray) -> np.ndarray:
    return beta[0] + x @ beta[1:]


@dataclass(frozen=True)
class HarFit:
    beta: np.ndarray                 # intercept, har_h, har_d, har_w (read-only)
    smear: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "beta", frozen_array(self.beta))
        object.__setattr__(self, "smear", float(self.smear))


@dataclass(frozen=True)
class SymbolFit:
    """Everything a refit learns for one symbol: the instrument it was fitted under, the profile, the floors and F1 per
    horizon. Read-only after the fit."""

    symbol: str
    instrument: Instrument
    profile: SeasonalProfile
    floor_raw: float
    floor_star: float
    har: Mapping[Horizon, HarFit]

    def __post_init__(self) -> None:
        object.__setattr__(self, "har", MappingProxyType(dict(self.har)))


def fit_symbol(panel: pd.DataFrame, instrument: Instrument, anchor: pd.Timestamp, horizons: tuple[Horizon, ...],
               train_months: int) -> SymbolFit | None:
    """Fit on the bars closed by ``anchor`` in the ``train_months`` before it. A target window never reaches the anchor
    (the last h origins are embargoed). None when the symbol has fewer than 4 weeks of training bars; ``PanelError``
    when the training bars cannot support a fit (flat prices, too few usable rows)."""
    idx = panel.index
    pos_a = int(idx.searchsorted(anchor - HOUR, side="right"))         # bars whose close (open + 1 h) <= anchor
    train_lo = int(idx.searchsorted(train_start(anchor, train_months)))
    week = instrument.bars_per_week
    if pos_a - train_lo < MIN_TRAIN_WEEKS * week:
        return None
    w0 = max(0, train_lo - week)
    work = panel.iloc[w0:pos_a]
    profile = SeasonalProfile.fit(panel.iloc[train_lo:pos_a])
    rv = work["rv"].to_numpy(dtype=np.float64)
    s = profile.expected(work)
    rv_star = rv / s
    lo = train_lo - w0
    fit_rv, fit_star = rv[lo:], rv_star[lo:]
    min_rows = MIN_ROWS_WEEKS * week
    if (fit_rv > 0).sum() < min_rows:
        raise PanelError(f"{instrument.name}: {(fit_rv > 0).sum()} training hours with positive RV, a fit needs "
                         f"{min_rows} (flat or stale prices)")
    floor_raw = float(np.quantile(fit_rv[fit_rv > 0], FLOOR_Q))
    floor_star = float(np.quantile(fit_star[fit_star > 0], FLOOR_Q))
    x_star = har_features(rv_star, instrument, floor_star)
    fits = {}
    for hz in horizons:
        h = hz.bars(instrument)
        v = forward_sum(work["rv"], h).to_numpy()
        big_s = forward_sum(pd.Series(s, index=work.index), h).to_numpy()
        train = np.arange(lo, len(work) - h)
        y = np.log(np.maximum(v / big_s, floor_star))
        try:
            beta, smear = ols_smear(x_star[train], y[train], min_rows)
        except PanelError as exc:
            raise PanelError(f"{instrument.name} {hz}: {exc}") from exc
        fits[hz] = HarFit(beta, smear)
    return SymbolFit(instrument.name, instrument, profile, floor_raw, floor_star, fits)


def deseasonalised(panel: pd.DataFrame, fit: SymbolFit, lo: int, hi: int, instrument: Instrument
                   ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For panel rows [lo, hi): the HAR inputs on RV* (columns ``HAR_COLUMNS``), S_t and RV*. ``lo`` must leave a week
    of history before the first row that is used."""
    work = panel.iloc[lo:hi]
    s = fit.profile.expected(work)
    rv_star = work["rv"].to_numpy(dtype=np.float64) / s
    return har_features(rv_star, instrument, fit.floor_star), s, rv_star
