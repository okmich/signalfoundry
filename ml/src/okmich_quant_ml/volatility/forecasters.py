"""F1, HAR seasonal: the clock's expected variance times HAR on deseasonalised RV, one OLS per horizon.

Inputs at t: ln RV*_t, ln mean RV* over the last day and over the last week (``bars_per_day`` and ``bars_per_week``
kept bars), each floored at the training 0.5% quantile of positive RV*. Target: ln(V_{t,h} / S_{t,h}), floored, where
V_{t,h} is the RV summed over the next h kept bars. Forecast: V̂_{t,h} = S_{t,h} · exp(x_t′β) · smear, with the
Duan smear mean(exp(residual)) on the training rows.
"""
from __future__ import annotations

import enum
from dataclasses import dataclass

import numpy as np
import pandas as pd

from okmich_quant_ml.volatility.errors import PanelError
from okmich_quant_ml.volatility.instruments import Instrument
from okmich_quant_ml.volatility.profile import SeasonalProfile
from okmich_quant_ml.volatility.schedule import train_start

FLOOR_Q = 0.005
MIN_TRAIN_WEEKS = 4
HAR_COLUMNS = ("har_h", "har_d", "har_w")


class Horizon(enum.StrEnum):
    H1 = "h1"
    H4 = "h4"
    DAY = "day"

    def bars(self, instrument: Instrument) -> int:
        return {Horizon.H1: 1, Horizon.H4: 4, Horizon.DAY: instrument.bars_per_day}[self]


def har_features(rv: pd.Series, instrument: Instrument, floor: float) -> pd.DataFrame:
    """ln of the last bar's value and of its mean over the last day and the last week (rows <= t only)."""
    day = rv.rolling(instrument.bars_per_day, min_periods=instrument.bars_per_day).mean()
    week = rv.rolling(instrument.bars_per_week, min_periods=instrument.bars_per_week).mean()
    return pd.DataFrame({"har_h": np.log(rv.clip(lower=floor)), "har_d": np.log(day.clip(lower=floor)),
                         "har_w": np.log(week.clip(lower=floor))}, index=rv.index)


def forward_sum(values: pd.Series, h: int) -> pd.Series:
    """Sum of values[t+1 .. t+h]; NaN where fewer than h rows remain."""
    rev = values.iloc[::-1].rolling(h, min_periods=h).sum().iloc[::-1]
    return rev.shift(-1)


def ols_smear(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, float]:
    """OLS coefficients with intercept on the finite rows, and the Duan smear mean(exp(residual))."""
    ok = np.isfinite(y) & np.isfinite(x).all(axis=1)
    design = np.c_[np.ones(ok.sum()), x[ok]]
    beta, *_ = np.linalg.lstsq(design, y[ok], rcond=None)
    resid = y[ok] - design @ beta
    return beta, float(np.mean(np.exp(resid)))


def predict_linear(beta: np.ndarray, x: np.ndarray) -> np.ndarray:
    return beta[0] + x @ beta[1:]


@dataclass(frozen=True)
class HarFit:
    beta: np.ndarray                 # intercept, har_h, har_d, har_w
    smear: float


@dataclass(frozen=True)
class SymbolFit:
    """Everything a refit learns for one symbol: the profile, the floors and F1 per horizon."""

    symbol: str
    profile: SeasonalProfile
    floor_raw: float
    floor_star: float
    har: dict[Horizon, HarFit]


def fit_symbol(panel: pd.DataFrame, instrument: Instrument, anchor: pd.Timestamp, horizons: tuple[Horizon, ...],
               train_months: int) -> SymbolFit | None:
    """Fit on the ``train_months`` before ``anchor``. A target window never reaches the anchor (the last h origins are
    embargoed). None when the symbol has fewer than 4 weeks of training bars."""
    idx = panel.index
    pos_a = int(idx.searchsorted(anchor))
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
    if not (fit_rv > 0).any():
        raise PanelError(f"{instrument.name}: no positive RV in the training window")
    floor_raw = float(np.quantile(fit_rv[fit_rv > 0], FLOOR_Q))
    floor_star = float(np.quantile(fit_star[fit_star > 0], FLOOR_Q))
    x_star = har_features(pd.Series(rv_star, index=work.index), instrument, floor_star).to_numpy()
    fits = {}
    for hz in horizons:
        h = hz.bars(instrument)
        v = forward_sum(work["rv"], h).to_numpy()
        big_s = forward_sum(pd.Series(s, index=work.index), h).to_numpy()
        train = np.arange(lo, len(work) - h)
        y = np.log(np.maximum(v / big_s, floor_star))
        beta, smear = ols_smear(x_star[train], y[train])
        fits[hz] = HarFit(beta, smear)
    return SymbolFit(instrument.name, profile, floor_raw, floor_star, fits)


def deseasonalised(panel: pd.DataFrame, fit: SymbolFit, lo: int, hi: int, instrument: Instrument
                   ) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """For panel rows [lo, hi): the HAR inputs on RV*, S_t and RV*. ``lo`` must leave a week of history before the
    first row that is used."""
    work = panel.iloc[lo:hi]
    s = fit.profile.expected(work)
    rv_star = work["rv"].to_numpy(dtype=np.float64) / s
    x = har_features(pd.Series(rv_star, index=work.index), instrument, fit.floor_star)
    return x, s, rv_star
