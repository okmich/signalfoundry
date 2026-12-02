"""The forecasters: F1 (HAR seasonal) and the ridge on B3 that F2 (pooled) and F3 (own symbol) fit.

F1: the clock's expected variance times HAR on deseasonalised RV, one OLS per horizon. Inputs at t: ln RV*_t, ln mean
RV* over the last day and over the last week (``bars_per_day`` and ``bars_per_week`` kept bars), each floored at the
training 0.5% quantile of positive RV*. Target: ln(V_{t,h} / S_{t,h}), floored, where V_{t,h} is the RV summed over the
next h kept bars. Forecast: V̂_{t,h} = S_{t,h} · exp(x_t′β) · smear, with the Duan smear mean(exp(residual)) on the
training rows.

Ridge (spec §3.4): the same target on the B3 inputs, for all three horizons at once. Training origins end one trading
day before the anchor. One cutoff time splits them for every symbol (``ridge_cutoff``: 85% of the way from the
training window's start to the anchor, on the hour; an own-ridge symbol outside the pooled fit splits its own history
the same way): the fit rows are the origins whose target has closed by the cutoff, the calibration rows the origins
from it on. Everything fitted is fitted on the fit side only: each symbol's
profile and floor for the ridge (``RidgePrep``, kept in the state and used to forecast), the basket profiles of the
cross-asset input, and the standardisation of the inputs and targets on the finite fit rows (a missing input is set
to the fit mean, 0 after scaling). α comes from {0.1, 1, 10, 100, 1000}, per horizon, by QLIKE on the calibration rows
after smearing; the smear is per symbol, on that symbol's calibration rows. F2 fits one ridge over every pool symbol's
rows plus asset-class dummies; F3 one per symbol.
"""
from __future__ import annotations

import dataclasses
import enum
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType

import numpy as np
import pandas as pd
import scipy.linalg

from okmich_quant_ml.volatility.errors import PanelError
from okmich_quant_ml.volatility.instruments import Instrument
from okmich_quant_ml.volatility.profile import SeasonalProfile, frozen_array
from okmich_quant_ml.volatility.schedule import HOUR, train_start

FLOOR_Q = 0.005
MIN_TRAIN_WEEKS = 4                  # fewer training bars than this many weeks: no fit for the symbol at this anchor
MIN_ROWS_WEEKS = 2                   # usable regression rows and positive-RV hours a fit needs, in weeks of bars
HAR_COLUMNS = ("har_h", "har_d", "har_w")
ALPHAS = (0.1, 1.0, 10.0, 100.0, 1000.0)
CAL_SHARE = 0.15
SCALE_EPS = 1e-12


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


RIDGE_HORIZONS = (Horizon.H1, Horizon.H4, Horizon.DAY)       # a ridge model always serves all three


def ridge_cutoff(anchor: pd.Timestamp, train_months: int, first: pd.Timestamp | None = None) -> pd.Timestamp:
    """The fit / calibration cutoff of a ridge fitted at ``anchor``: 85% of the way from the training window's start
    (or ``first``, a later first training bar) to the anchor, on the hour. The pool's models share the one of the full
    window; an own-ridge symbol outside the pooled fit splits its own history."""
    start = train_start(anchor, train_months)
    if first is not None and first > start:
        start = first
    return (start + (1 - CAL_SHARE) * (anchor - start)).floor("h")


def split_at(index: pd.DatetimeIndex, train: np.ndarray, label_closed: np.ndarray,
             cutoff: pd.Timestamp) -> tuple[np.ndarray, np.ndarray]:
    """(fit, calibration) training origins at ``cutoff``: the origins whose target has closed by it
    (``label_closed``, per row) and those from it on."""
    return train[label_closed[train]], train[np.asarray(index[train] >= cutoff)]


@dataclass(frozen=True)
class RidgePrep:
    """A symbol's preprocessing for the ridge, fitted on the bars closed by the ridge cutoff: the seasonal profile and
    the floor of RV*. The ridge forecasts with it."""

    profile: SeasonalProfile
    floor_star: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "floor_star", float(self.floor_star))


def fit_ridge_prep(panel: pd.DataFrame, instrument: Instrument, anchor: pd.Timestamp, train_months: int,
                   cutoff: pd.Timestamp) -> RidgePrep | None:
    """``RidgePrep`` on the training bars closed by ``cutoff``; None with fewer than 4 weeks of them. ``PanelError``
    when they cannot support a profile (flat prices, too few positive hours)."""
    idx = panel.index
    lo = int(idx.searchsorted(train_start(anchor, train_months)))
    hi = int(idx.searchsorted(cutoff - HOUR, side="right"))
    week = instrument.bars_per_week
    if hi - lo < MIN_TRAIN_WEEKS * week:
        return None
    rows = panel.iloc[lo:hi]
    profile = SeasonalProfile.fit(rows)
    star = rows["rv"].to_numpy(dtype=np.float64) / profile.expected(rows)
    if (star > 0).sum() < MIN_ROWS_WEEKS * week:
        raise PanelError(f"{instrument.name}: {(star > 0).sum()} hours with positive RV before the ridge cutoff, a fit "
                         f"needs {MIN_ROWS_WEEKS * week}")
    return RidgePrep(profile, float(np.quantile(star[star > 0], FLOOR_Q)))


def calibration(pred: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-horizon Duan smear mean(exp(residual)) on the finite rows, and the QLIKE it implies (calibration rows)."""
    resid = y - pred
    smear = np.array([np.mean(np.exp(resid[np.isfinite(resid[:, j]), j])) for j in range(resid.shape[1])])
    ratio = np.exp(resid) / smear
    return smear, np.nanmean(ratio - np.log(ratio) - 1.0, axis=0)


@dataclass(frozen=True)
class RidgeModel:
    """One ridge per horizon (``RIDGE_HORIZONS``) on inputs standardised on the fit rows, and the smear per symbol.

    ``predict`` returns ln(V / S) before the smear: V̂ = S · exp(prediction) · smear[symbol]. Read-only after the
    fit."""

    columns: tuple[str, ...]
    x_mean: np.ndarray               # (p,)
    x_scale: np.ndarray              # (p,)
    y_mean: np.ndarray               # (3,)
    y_scale: np.ndarray              # (3,)
    coef: np.ndarray                 # (3, p)
    intercept: np.ndarray            # (3,)
    alpha: np.ndarray                # (3,)
    smear: Mapping[str, np.ndarray] = field(default_factory=dict)     # symbol -> (3,)

    def __post_init__(self) -> None:
        object.__setattr__(self, "columns", tuple(self.columns))
        for name in ("x_mean", "x_scale", "y_mean", "y_scale", "coef", "intercept", "alpha"):
            object.__setattr__(self, name, frozen_array(getattr(self, name)))
        object.__setattr__(self, "smear", MappingProxyType({s: frozen_array(v) for s, v in self.smear.items()}))

    def predict(self, x: np.ndarray) -> np.ndarray:
        """(n, 3) ln(V / S) before the smear; a missing input counts as its fit mean."""
        xs = np.nan_to_num((x - self.x_mean) / self.x_scale, nan=0.0)
        return (xs @ self.coef.T + self.intercept) * self.y_scale + self.y_mean

    def alphas(self) -> dict[Horizon, float]:
        return {hz: float(a) for hz, a in zip(RIDGE_HORIZONS, self.alpha)}


def fit_ridge(x: np.ndarray, y: np.ndarray, fit_rows: np.ndarray, cal_rows: np.ndarray, columns: tuple[str, ...],
              alphas: Mapping[Horizon, float] | None = None, min_rows: int = 1) -> RidgeModel:
    """The ridge per horizon on the finite fit rows (inputs and targets standardised there). ``alphas`` None tunes each
    horizon's α over ``ALPHAS`` by QLIKE on ``cal_rows`` after smearing; the model has no smear yet (``with_smear``).
    ``PanelError`` with fewer than ``min_rows`` finite fit rows, a target without variation or without a finite
    calibration row."""
    if not np.isfinite(y[cal_rows]).any(axis=0).all():
        raise PanelError("a ridge target has no finite calibration row (the smear and α need them)")
    ok = np.isfinite(x[fit_rows]).all(axis=1) & np.isfinite(y[fit_rows]).all(axis=1)
    xf, yf = x[fit_rows][ok], y[fit_rows][ok]
    if len(xf) < max(min_rows, xf.shape[1] + 1):
        raise PanelError(f"{len(xf)} finite ridge fit rows (need {max(min_rows, xf.shape[1] + 1)})")
    x_mean, x_scale = xf.mean(axis=0), xf.std(axis=0)
    x_scale[x_scale < SCALE_EPS] = 1.0
    xs = (xf - x_mean) / x_scale
    y_mean, y_scale = yf.mean(axis=0), yf.std(axis=0)
    if (y_scale < SCALE_EPS).any():
        raise PanelError("a ridge target has no variation on the fit rows")
    ys = (yf - y_mean) / y_scale
    # scikit-learn's Ridge (cholesky, intercept): centre, solve (XᵀX + αI)β = Xᵀy, intercept = ȳ - x̄β; XᵀX once
    xs_mean, ys_mean = xs.mean(axis=0), ys.mean(axis=0)
    centred = xs - xs_mean
    gram = centred.T @ centred
    rhs = centred.T @ (ys - ys_mean)

    def solve(j: int, a: float) -> tuple[np.ndarray, float]:
        lhs = gram.copy()
        lhs.flat[::lhs.shape[0] + 1] += a
        coef = scipy.linalg.solve(lhs, rhs[:, j], assume_a="pos", overwrite_a=True)
        return coef, float(ys_mean[j] - xs_mean @ coef)

    n_h = y.shape[1]
    if alphas is not None:
        chosen = [float(alphas[hz]) for hz in RIDGE_HORIZONS[:n_h]]
        solved = [solve(j, chosen[j]) for j in range(n_h)]
    else:
        xc = np.nan_to_num((x[cal_rows] - x_mean) / x_scale, nan=0.0)
        trials, scores = [], []
        for a in ALPHAS:
            fits = [solve(j, a) for j in range(n_h)]
            pred = np.column_stack([xc @ c + b for c, b in fits]) * y_scale + y_mean
            scores.append(calibration(pred, y[cal_rows])[1])
            trials.append(fits)
        best = [int(np.nanargmin(np.array(scores)[:, j])) for j in range(n_h)]
        chosen = [ALPHAS[k] for k in best]
        solved = [trials[best[j]][j] for j in range(n_h)]
    return RidgeModel(columns, x_mean, x_scale, y_mean, y_scale, np.vstack([c for c, _ in solved]),
                      np.array([b for _, b in solved]), np.array(chosen))


def with_smear(model: RidgeModel, smear: Mapping[str, np.ndarray]) -> RidgeModel:
    """The model with each symbol's smear (3,) added."""
    return dataclasses.replace(model, smear={**model.smear, **smear})
