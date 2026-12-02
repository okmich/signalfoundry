"""The vol-targeting books: a position sized so that its variance over the coming span stays at a
target.

- **V1, daily book:** decide at the close of the 09:00-10:00 New York bar every trading day (``Cadence.WEEKLY``: the
  first decision of each week), w = min(sqrt(σ*² / σ̂²), cap) over the span to the next decision, held from the next
  bar.
- **V2 / V3, band books:** check every hour against the same rule on the next trading day's span forecast (F1's span
  model for V2, the pooled ridge's for V3); trade to the target only when |ln(target / held)| exceeds the band. A check
  whose next bar opens in the reopen hours (18:00, 19:00 New York) is skipped on indices and FX.

The book's variance per bar at unit weight is rv + gap² + hole_var: ``gap`` is the move before the hour's realised
variance starts (the jump from the previous close to a reopen; 0 inside a continuous session) and ``hole_var`` the
squared moves across the 5-minute bars missing inside the hour, so every move a held position carries is counted once.
That one variance trains the span models, measures σ*² and scores the weekly yardstick.

The books read their own span models: trained on that variance at every hourly origin of the training window whose
span has closed by the anchor. F1's span model is OLS on B1 with an in-sample smear; the pooled ridge's is the
standardised ridge on B3 (plus the week's release counts for the weekly span), α chosen by QLIKE after smearing on the
calibration origins after one cutoff time shared by the pool, then fitted on every origin with a per-symbol in-sample
smear.

Execution (backtests): a weight set at a decision bar's close fills where the next bar's realised variance starts (at
the reopen after a closure); the weight held before the fill earns the gap, the new weight the rest of the bar
(``simulate``). Cost: |Δw| × half the fill bar's spread × point / close; building the first position is free. A panel
without a usable spread needs a fixed spread from the caller; otherwise the cost is NaN, never a silent 0.
"""
from __future__ import annotations

import enum
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType

import numpy as np
import pandas as pd

from okmich_quant_core.market_session import NEW_YORK
from okmich_quant_ml.volatility.calendar import HolidayDates, ReleaseCalendar
from okmich_quant_ml.volatility.errors import PanelError
from okmich_quant_ml.volatility.forecasters import (MIN_TRAIN_WEEKS, HarFit, Horizon, RidgeModel, fit_ridge, forward_sum,
                                                    har_features, ols_smear, predict_linear, split_at, with_smear)
from okmich_quant_ml.volatility.inputs import (B3_COLUMNS, CLASS_COLUMNS, HOUR_NS, CrossFactor, b3_matrix,
                                               class_dummies, next_rows)
from okmich_quant_ml.volatility.instruments import AssetClass, Instrument
from okmich_quant_ml.volatility.profile import SeasonalProfile
from okmich_quant_ml.volatility.schedule import HOUR, schedule_grid, train_start

W_CAP = 3.0
BAND = 0.20
DECISION_HOUR_NY = 9                      # decide on the 09:00-10:00 New York bar, trade at its close
REOPEN_EXEC_HOURS = (18, 19)              # New York hours of the daily reopen after the roll
WEEK = pd.Timedelta(days=7)
FLOOR_Q = 0.005
WEEK_EVENT_COLUMNS = ("events_next_week", "major_next_week")
REOPEN_SKIP_CLASSES = frozenset({AssetClass.INDEX, AssetClass.FX})     # decision D4: off for metals
BAND_CLASSES = frozenset({AssetClass.INDEX, AssetClass.METAL})        # X14: no band gain on FX (V2)


class BookKind(enum.StrEnum):
    DAILY = "daily"
    BAND = "band"


class Cadence(enum.StrEnum):
    DAILY = "daily"
    WEEKLY = "weekly"


class TargetMode(enum.StrEnum):
    TRAILING_12M = "trailing_12m"         # the symbol's mean span variance over the 12 months before the first refit
    FIXED_ANNUAL = "fixed_annual"         # a desk target: σ*² = target_annual_vol² / decisions per year


class SpanForecaster(enum.StrEnum):
    HAR_SEASONAL = "har_seasonal"         # V1, V2
    RIDGE_POOLED = "ridge_pooled"         # V3


@dataclass(frozen=True)
class BookConfig:
    kind: BookKind = BookKind.DAILY
    forecaster: SpanForecaster = SpanForecaster.HAR_SEASONAL
    cadence: Cadence = Cadence.DAILY
    band: float = BAND
    cap: float = W_CAP
    target: TargetMode = TargetMode.TRAILING_12M
    target_annual_vol: float | None = None
    skip_exec_hours_ny: tuple[int, ...] | None = None   # None: (18, 19) on indices and FX, () elsewhere
    allow_any_class: bool = False                       # a band book on FX or crypto only when True
    spread: float | None = None                         # fixed spread in points, for a panel without a usable one

    def __post_init__(self) -> None:
        for name, enum_type in (("kind", BookKind), ("forecaster", SpanForecaster), ("cadence", Cadence),
                                ("target", TargetMode)):
            object.__setattr__(self, name, enum_type(getattr(self, name)))
        if self.kind is BookKind.BAND and self.cadence is not Cadence.DAILY:
            raise ValueError("a band book checks against the next trading day's span: cadence must be DAILY")
        if not (0.0 <= self.band < 1.0) or not self.cap > 0:
            raise ValueError("band must be in [0, 1) and cap positive")
        if self.target is TargetMode.FIXED_ANNUAL and not (self.target_annual_vol and self.target_annual_vol > 0):
            raise ValueError("TargetMode.FIXED_ANNUAL needs a positive target_annual_vol")
        if self.skip_exec_hours_ny is not None:
            object.__setattr__(self, "skip_exec_hours_ny", tuple(int(h) for h in self.skip_exec_hours_ny))

    def check(self, instrument: Instrument) -> None:
        """``ValueError`` when the book does not fit the symbol (the band book's scope guard, X14)."""
        if (self.kind is BookKind.BAND and instrument.asset_class not in BAND_CLASSES and not self.allow_any_class):
            raise ValueError(f"{instrument.name}: the band book showed no gain on {instrument.asset_class}; pass "
                             f"allow_any_class=True to use it anyway")

    def skip_hours(self, instrument: Instrument) -> tuple[int, ...]:
        if self.kind is not BookKind.BAND:
            return ()
        if self.skip_exec_hours_ny is not None:
            return self.skip_exec_hours_ny
        return REOPEN_EXEC_HOURS if instrument.asset_class in REOPEN_SKIP_CLASSES else ()

    def to_record(self) -> dict:
        return {"kind": str(self.kind), "forecaster": str(self.forecaster), "cadence": str(self.cadence),
                "band": self.band, "cap": self.cap, "target": str(self.target),
                "target_annual_vol": self.target_annual_vol,
                "skip_exec_hours_ny": None if self.skip_exec_hours_ny is None else list(self.skip_exec_hours_ny),
                "allow_any_class": self.allow_any_class, "spread": self.spread}


def span_cadence(book: BookConfig) -> Cadence:
    """The span the book's forecast covers: the next trading day for the daily and band books, the week for weekly."""
    return book.cadence


# -- panel and spans ------------------------------------------------------------------------------------------------
def with_gap(panel: pd.DataFrame) -> pd.DataFrame:
    """The panel with ``rv`` replaced by the book's variance per bar at unit weight, rv + gap² + hole_var: every move
    of the return counted once (``gap`` is the move before the hour's realised variance starts, 0 inside a continuous
    session, and ``hole_var`` the squared moves across the 5-minute bars missing inside the hour; see
    ``hourly_panel``). A new frame; the panel is left as it is."""
    out = panel.copy(deep=False)
    out["rv"] = (panel["rv"].to_numpy(dtype=np.float64)
                 + np.nan_to_num(panel["gap"].to_numpy(dtype=np.float64), nan=0.0) ** 2
                 + panel["hole_var"].to_numpy(dtype=np.float64))
    return out


def span_sum(values: np.ndarray, index: pd.DatetimeIndex, instrument: Instrument, cadence: Cadence,
             known_until: pd.Timestamp | None = None) -> np.ndarray:
    """Σ values over each origin's span of kept rows; NaN where the panel ends first. A weekly span is complete when
    t + 7 days is no later than ``known_until`` (the open of the last bar known to be closed; default: the panel's
    last bar), so a span that ends while the market is shut counts once its last bar has closed."""
    values = np.asarray(values, dtype=np.float64)
    if cadence is Cadence.DAILY:
        return forward_sum(pd.Series(values), instrument.bars_per_day).to_numpy()
    bad = ~np.isfinite(values)                              # a bad value spoils only the spans that hold it
    csum, nbad = np.r_[0.0, np.cumsum(np.where(bad, 0.0, values))], np.r_[0, np.cumsum(bad)]
    end, own = index.searchsorted(index + WEEK, side="right"), np.arange(len(index)) + 1
    out = csum[end] - csum[own]
    out[(nbad[end] - nbad[own] > 0) | ((index + WEEK) > (index[-1] if known_until is None else known_until))] = np.nan
    return out


def span_closed(index: pd.DatetimeIndex, instrument: Instrument, cadence: Cadence, at: pd.Timestamp) -> np.ndarray:
    """Whether each origin's span has closed by ``at``: its next trading day's kept bars all opened before ``at``, or
    t + 7 days is no later than the last hour closed by ``at`` (never by knowing the market stays shut after it)."""
    if cadence is Cadence.WEEKLY:
        return np.asarray(index + WEEK <= at - HOUR)
    return np.arange(len(index)) + instrument.bars_per_day < int(index.searchsorted(at))


def week_events(index: pd.DatetimeIndex, releases: ReleaseCalendar) -> np.ndarray:
    """(n, 2): the scheduled releases in the bars opening in (t, t + 7 days], and whether a major one is among them."""
    lo, hi = index.as_unit("ns").asi8 + HOUR_NS, (index + WEEK).as_unit("ns").asi8 + HOUR_NS
    n_all = np.searchsorted(releases.stamps, hi, side="left") - np.searchsorted(releases.stamps, lo, side="left")
    n_major = (np.searchsorted(releases.major_stamps, hi, side="left")
               - np.searchsorted(releases.major_stamps, lo, side="left"))
    return np.c_[n_all.astype(float), (n_major > 0).astype(float)]


# -- span models ----------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class SpanFit:
    """One symbol's span model: the profile and floor on the gap panel and F1's span OLS per cadence."""

    symbol: str
    profile: SeasonalProfile
    floor_star: float
    har: Mapping[Cadence, HarFit]

    def __post_init__(self) -> None:
        object.__setattr__(self, "har", MappingProxyType(dict(self.har)))


@dataclass(frozen=True)
class SpanWindow:
    """One symbol's training window at an anchor on the gap panel: rows [w0, pos_a) of the panel."""

    symbol: str
    instrument: Instrument
    work: pd.DataFrame
    lo: int                               # first training origin (work position)
    s: np.ndarray                         # expected RV on the gap profile
    floor_star: float
    profile: SeasonalProfile
    anchor: pd.Timestamp


def span_window(gap_panel: pd.DataFrame, instrument: Instrument, anchor: pd.Timestamp, train_months: int,
                fit_until: pd.Timestamp | None = None) -> SpanWindow | None:
    """The bars closed by ``anchor`` in the ``train_months`` before it (plus a week of history), with the gap profile
    and floor fitted on the training bars closed by ``fit_until`` (default: all of them; the ridge cutoff for α's fit
    side); None with 4 weeks of training bars, or of bars to fit on, or fewer."""
    idx = gap_panel.index
    pos_a = int(idx.searchsorted(anchor - HOUR, side="right"))
    train_lo = int(idx.searchsorted(train_start(anchor, train_months)))
    pos_f = pos_a if fit_until is None else min(pos_a, int(idx.searchsorted(fit_until - HOUR, side="right")))
    week = instrument.bars_per_week
    if pos_a - train_lo <= MIN_TRAIN_WEEKS * week or pos_f - train_lo <= MIN_TRAIN_WEEKS * week:
        return None
    profile = SeasonalProfile.fit(gap_panel.iloc[train_lo:pos_f])
    w0 = max(0, train_lo - week)
    work = gap_panel.iloc[w0:pos_a]
    s = profile.expected(work)
    rv_star = work["rv"].to_numpy(dtype=np.float64) / s
    lo = train_lo - w0
    fit_star = rv_star[lo:pos_f - w0]
    if (fit_star > 0).sum() < 2:
        raise PanelError(f"{instrument.name}: no positive gap RV in the training window")
    return SpanWindow(instrument.name, instrument, work, lo, s, float(np.quantile(fit_star[fit_star > 0], FLOOR_Q)),
                      profile, anchor)


def span_targets(window: SpanWindow, cadence: Cadence) -> tuple[np.ndarray, np.ndarray]:
    """(ln(V / S) floored, training origins): origins of the window whose span has closed by the anchor."""
    work, inst = window.work, window.instrument
    known = window.anchor - HOUR
    v = span_sum(work["rv"].to_numpy(dtype=np.float64), work.index, inst, cadence, known)
    big_s = span_sum(window.s, work.index, inst, cadence, known)
    y = np.log(np.maximum(v / big_s, window.floor_star))
    origins = np.arange(window.lo, len(work))
    closed = span_closed(work.index, inst, cadence, window.anchor)
    return y, origins[closed[origins] & np.isfinite(v[origins])]


def fit_span_har(window: SpanWindow, cadences: tuple[Cadence, ...]) -> SpanFit:
    """F1's span model per cadence: OLS on B1 (HAR on gap RV*) over every training origin, in-sample Duan smear."""
    x = har_features(window.work["rv"].to_numpy(dtype=np.float64) / window.s, window.instrument, window.floor_star)
    har = {}
    for c in cadences:
        y, train = span_targets(window, c)
        beta, smear = ols_smear(x[train], y[train])
        har[c] = HarFit(beta, smear)
    return SpanFit(window.symbol, window.profile, window.floor_star, har)


@dataclass(frozen=True)
class SpanRidgeRows:
    symbol: str
    instrument: Instrument
    x: np.ndarray
    y: np.ndarray                         # (n, 1)
    train: np.ndarray
    fit: np.ndarray
    cal: np.ndarray


def span_ridge_rows(window: SpanWindow, cadence: Cadence, holidays: HolidayDates, releases: ReleaseCalendar,
                    cross: CrossFactor, cutoff: pd.Timestamp | None = None) -> SpanRidgeRows:
    """B3 (plus the week's release counts for the weekly span) on the gap panel, the span target, and, at ``cutoff``
    (the ridge cutoff, for α), the fit origins (span closed by it) and the calibration origins (from it on)."""
    work, inst = window.work, window.instrument
    now, day_mean = cross.at(work.index)
    x = b3_matrix(work, window.s, window.floor_star, inst, next_rows(work.index, inst.bars_per_day), holidays,
                  releases, now, day_mean)
    if cadence is Cadence.WEEKLY:
        x = np.c_[x, week_events(work.index, releases)]
    y, train = span_targets(window, cadence)
    if len(train) < 2:
        raise PanelError(f"{inst.name}: no {cadence} span closed by {window.anchor} in the training window")
    if cutoff is None:
        fit, cal = train[:0], train[:0]
    else:
        fit, cal = split_at(work.index, train, span_closed(work.index, inst, cadence, cutoff), cutoff)
    return SpanRidgeRows(inst.name, inst, x, y[:, None], train, fit, cal)


def span_columns(cadence: Cadence) -> tuple[str, ...]:
    return B3_COLUMNS + (WEEK_EVENT_COLUMNS if cadence is Cadence.WEEKLY else ()) + CLASS_COLUMNS


def _stacked(rows_by: Mapping[str, SpanRidgeRows]) -> tuple[list[str], np.ndarray, np.ndarray, dict[str, int]]:
    members = list(rows_by)
    x = np.vstack([np.c_[rows_by[s].x, class_dummies(rows_by[s].instrument, len(rows_by[s].x))] for s in members])
    y = np.vstack([rows_by[s].y for s in members])
    return members, x, y, dict(zip(members, np.cumsum([0] + [len(rows_by[s].x) for s in members])))


def tune_span_alpha(rows_by: Mapping[str, SpanRidgeRows], cadence: Cadence) -> float:
    """The pooled span ridge's α: QLIKE after smearing on the pooled calibration origins, the ridge fitted on the fit
    origins (rows built on the fit-side preprocessing and split at the ridge cutoff, see ``span_ridge_rows``)."""
    members, x, y, offsets = _stacked(rows_by)
    fit_rows = np.concatenate([rows_by[s].fit + offsets[s] for s in members])
    cal_rows = np.concatenate([rows_by[s].cal + offsets[s] for s in members])
    return float(fit_ridge(x, y, fit_rows, cal_rows, span_columns(cadence)).alpha[0])


def fit_span_ridge(rows_by: Mapping[str, SpanRidgeRows], cadence: Cadence, alpha: float) -> RidgeModel:
    """The pooled span ridge at ``alpha``, fitted on every training origin, with each symbol's in-sample smear; a
    symbol whose smear is not finite and positive has no usable fit (F1's span model serves it)."""
    members, x, y, offsets = _stacked(rows_by)
    columns = span_columns(cadence)
    train = np.concatenate([rows_by[s].train + offsets[s] for s in members])
    model = fit_ridge(x, y, train, train, columns, {Horizon.H1: alpha})
    smear = {}
    for s in members:
        rows = rows_by[s].train + offsets[s]
        ok = np.isfinite(x[rows]).all(axis=1) & np.isfinite(y[rows, 0])
        value = np.mean(np.exp(y[rows][ok, 0] - model.predict(x[rows][ok])[:, 0])) if ok.any() else np.nan
        if np.isfinite(value) and value > 0:                # else the member has no usable fit (F1 serves it)
            smear[s] = np.array([value])
    return with_smear(model, smear)


# -- targets, decisions, the book -----------------------------------------------------------------------------------
def target_variance(gap_panel: pd.DataFrame, instrument: Instrument, cadence: Cadence, start: pd.Timestamp,
                    months: int = 12) -> float:
    """σ*²: the mean span variance over the origins in the ``months`` before ``start`` whose span has closed by it."""
    idx = gap_panel.index
    lo, hi = int(idx.searchsorted(start - pd.DateOffset(months=months))), int(idx.searchsorted(start))
    v = span_sum(gap_panel["rv"].to_numpy(dtype=np.float64), idx, instrument, cadence, start - HOUR)
    rows = np.arange(lo, hi)
    rows = rows[span_closed(idx, instrument, cadence, start)[rows] & np.isfinite(v[rows])]
    if not len(rows):
        raise PanelError(f"{instrument.name}: no {cadence} span in the {months} months before {start}")
    return float(np.mean(v[rows]))


def decision_rows(index: pd.DatetimeIndex, instrument: Instrument, cadence: Cadence,
                  start: pd.Timestamp) -> np.ndarray:
    """Positions of the decision bars from ``start`` on: the 09:00 New York bar of every weekday (every day on crypto),
    or the first of them in each calendar week (chosen over the whole week, then cut at ``start``: a run that starts
    midweek has no decision until the next week's first)."""
    ny = index.tz_convert(NEW_YORK)
    ok = ny.hour == DECISION_HOUR_NY
    if not instrument.is_crypto:
        ok &= ny.dayofweek < 5
    rows = np.flatnonzero(ok)
    if cadence is Cadence.WEEKLY:
        day = ny[rows].tz_localize(None).normalize()
        week_start = day - pd.to_timedelta(day.dayofweek, unit="D")
        rows = rows[~pd.Series(week_start).duplicated().to_numpy()]
    return rows[rows >= int(index.searchsorted(start))]


def decisions_per_year(instrument: Instrument, cadence: Cadence, start: pd.Timestamp,
                       closures: pd.DataFrame | None = None) -> float:
    """Decision bars on the instrument's trading schedule (less the caller's closures) in the 12 months before
    ``start``: FIXED_ANNUAL's annualisation, known in advance, whatever the panel holds."""
    lo = start - pd.DateOffset(months=12)
    grid = schedule_grid(instrument, lo - WEEK, start, closures)
    rows = decision_rows(grid, instrument, cadence, lo)
    return float(np.sum(grid[rows] < start))


def weights(forecast: np.ndarray, target_var: float, cap: float = W_CAP) -> np.ndarray:
    return np.minimum(np.sqrt(target_var / np.asarray(forecast, dtype=np.float64)), cap)


def band_path(target: np.ndarray, band: float) -> np.ndarray:
    """Position after each check: unchanged while |ln(target / held)| <= ``band``, else moved to the target; the first
    check builds the position at the target."""
    held = np.empty(len(target))
    if not len(target):
        return held
    hi, lo = np.exp(band), np.exp(-band)
    w = float(target[0])
    for k, t in enumerate(target):
        if w > t * hi or w < t * lo:
            w = float(t)
        held[k] = w
    return held


def cost_rate(panel: pd.DataFrame, instrument: Instrument, spread: float | None = None) -> np.ndarray:
    """Half the bar's spread relative to price, per unit of |Δw|; NaN without a usable spread."""
    pts = (np.full(len(panel), float(spread)) if spread is not None
           else panel["spread"].to_numpy(dtype=np.float64) if "spread" in panel.columns
           else np.full(len(panel), np.nan))
    return 0.5 * pts * instrument.point / panel["close"].to_numpy(dtype=np.float64)


def simulate(panel: pd.DataFrame, rows: np.ndarray, w: np.ndarray, rate: np.ndarray) -> pd.DataFrame:
    """Per bar of ``panel`` (``hourly_panel``'s, with ``ret``, ``gap``, ``rv`` and ``hole_var``): the weight held after
    the bar's fill, P&L, variance, cost and |Δw|; NaN before the first decision.

    A weight set at a decision bar's close fills where the next bar's realised variance starts: in a continuous session
    at the decision bar's close, after a closure at the reopen. The exposure splits there: the weight held before the
    fill earns the bar's ``gap`` (previous close to the fill) and the weight after it the rest of the return (the
    5-minute returns and the moves across missing 5-minute bars), so P&L = w_before·gap + w_after·(ret - gap) and
    variance = w_before²·gap² + w_after²·(rv + hole_var), each move counted once. Cost = |Δw| × ``rate`` of the fill
    bar; building the first position is free."""
    n = len(panel)
    w_set = np.full(n, np.nan)
    w_set[rows] = w
    after = pd.Series(w_set).ffill().shift(1).to_numpy()
    before = np.r_[np.nan, after[:-1]]
    before = np.where(np.isnan(before) & np.isfinite(after), 0.0, before)      # flat before the first fill
    dw = np.abs(np.diff(np.r_[w[0], w])) if len(w) else np.zeros(0)
    cost, moved = np.zeros(n), np.zeros(n)
    ex = rows + 1
    keep = ex < n
    np.add.at(cost, ex[keep], np.where(dw[keep] > 0, dw[keep] * rate[ex[keep]], 0.0))
    moved[ex[keep]] = dw[keep]
    ret = panel["ret"].to_numpy(dtype=np.float64)
    gap = np.nan_to_num(panel["gap"].to_numpy(dtype=np.float64), nan=0.0)
    rv = panel["rv"].to_numpy(dtype=np.float64) + panel["hole_var"].to_numpy(dtype=np.float64)
    return pd.DataFrame({"w": after, "pnl": before * gap + after * (ret - gap),
                         "var": before ** 2 * gap ** 2 + after ** 2 * rv, "cost": cost, "dw": moved}, index=panel.index)


def held_book(panel: pd.DataFrame, effective: np.ndarray, w: np.ndarray, rate: np.ndarray) -> pd.DataFrame:
    """``simulate``'s columns for positions actually held: weight ``w[j]`` from ``effective[j]`` (UTC nanoseconds,
    ascending) until the next change.

    A bar's ``gap`` (the move from the previous close to where its realised variance starts) is carried by the weight
    held at the previous bar's close, so a change after that close, during a closure, fills at the reopen. The rest of
    the bar's return and its variance accrue evenly over its hour, the panel holding nothing finer, so changes inside a
    bar split it by time: P&L = w_gap·gap + mean(w)·(ret - gap) and variance = w_gap²·gap² + mean(w²)·(rv + hole_var),
    the means over the hour. A change exactly at a bar's open, the decision bar's close in a continuous session, holds
    the whole bar, as ``simulate``'s fills do. ``w`` is the weight at the bar's close; NaN until the first change,
    flat before it inside its bar. Cost: |Δw| × ``rate`` of the bar the change falls in (or fills at); the first
    position is free."""
    opens = panel.index.as_unit("ns").asi8
    n, hour = len(opens), HOUR.value
    t = np.asarray(effective, dtype=np.int64)
    w = np.asarray(w, dtype=np.float64)
    if not len(t):
        nan = np.full(n, np.nan)
        return pd.DataFrame({"w": nan, "pnl": nan, "var": nan, "cost": np.zeros(n), "dw": np.zeros(n)},
                            index=panel.index)
    closes = opens + hour
    prev_close = np.r_[opens[:1], closes[:-1]]
    j_open = np.searchsorted(t, opens, side="right") - 1                # the change in force at the bar's open
    j_close = np.searchsorted(t, closes, side="left") - 1               # the last change before its close
    j_gap = np.searchsorted(t, prev_close, side="left") - 1             # in force before the previous close
    w_open = np.where(j_open >= 0, w[np.maximum(j_open, 0)], 0.0)
    m1, m2 = w_open.copy(), w_open ** 2
    for k in np.flatnonzero(j_close > j_open):                          # changes inside the bar: split it by time
        inside = slice(j_open[k] + 1, j_close[k] + 1)
        share = np.diff(np.r_[opens[k], t[inside], closes[k]]) / hour
        held = np.r_[w_open[k], w[inside]]
        m1[k], m2[k] = share @ held, share @ held ** 2
    started = closes > t[0]                                             # the bar ends after the first change
    w_gap = np.where(j_gap >= 0, w[np.maximum(j_gap, 0)], 0.0)
    gap = np.nan_to_num(panel["gap"].to_numpy(dtype=np.float64), nan=0.0)
    ret = panel["ret"].to_numpy(dtype=np.float64)
    rv = panel["rv"].to_numpy(dtype=np.float64) + panel["hole_var"].to_numpy(dtype=np.float64)
    cost, moved = np.zeros(n), np.zeros(n)
    dw = np.abs(np.diff(np.r_[w[0], w]))
    bar = np.searchsorted(opens, t - hour, side="right")                # the first bar not closed by the change
    keep = bar < n
    np.add.at(cost, bar[keep], np.where(dw[keep] > 0, dw[keep] * rate[bar[keep]], 0.0))
    np.add.at(moved, bar[keep], dw[keep])
    w_end = np.where(j_close >= 0, w[np.maximum(j_close, 0)], np.nan)
    nan = np.full(n, np.nan)
    return pd.DataFrame({"w": np.where(started, w_end, nan),
                         "pnl": np.where(started, w_gap * gap + m1 * (ret - gap), nan),
                         "var": np.where(started, w_gap ** 2 * gap ** 2 + m2 * rv, nan),
                         "cost": cost, "dw": moved}, index=panel.index)


def weekly(book: pd.DataFrame, week_rows: np.ndarray, target_week_var: float | np.ndarray) -> pd.DataFrame:
    """Week k = bars in (week_rows[k], week_rows[k + 1]]: realised variance, q = sqrt(variance / target), tracking loss
    (ln q)², P&L, cost, net, turnover and ``end``, the week's last bar. A week whose first bar holds no position yet
    (before the first decision) is left out; a week with a trade at an unknown cost has cost and net NaN.
    ``target_week_var``: one σ*² for every week, or one per week_rows entry."""
    c = book[["var", "pnl", "cost", "dw"]].fillna(0.0).cumsum()
    unknown = np.r_[0, np.cumsum(np.isnan(book["cost"].to_numpy(dtype=np.float64)))]   # a trade at an unknown spread
    a, b = week_rows[:-1], week_rows[1:]
    held = np.isfinite(book["w"].to_numpy(dtype=np.float64)[a + 1])
    target = np.broadcast_to(np.asarray(target_week_var, dtype=np.float64), week_rows.shape)[:-1][held]
    a, b = a[held], b[held]
    out = pd.DataFrame({col: c[col].to_numpy()[b] - c[col].to_numpy()[a] for col in c.columns}, index=book.index[a])
    out.loc[unknown[b + 1] - unknown[a + 1] > 0, "cost"] = np.nan        # the week's cost is unknown, so is its net
    out["q"] = np.sqrt(out["var"] / target)
    with np.errstate(divide="ignore"):
        out["loss"] = np.log(out["q"]) ** 2                    # infinite for a week held flat (q = 0)
    out["net"] = out["pnl"] - out["cost"]
    out["end"] = book.index[b]
    return out.rename(columns={"dw": "turnover"})


@dataclass(frozen=True)
class BookTargets:
    """σ*² of each span (and of the weekly yardstick) for one symbol, measured once and carried by later states."""

    variance: Mapping[Cadence, float] = field(default_factory=dict)
    measured_at: pd.Timestamp | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "variance", MappingProxyType({Cadence(k): float(v) for k, v in self.variance.items()}))


def predict_span_har(fit: SpanFit, cadence: Cadence, x_b1: np.ndarray, big_s: np.ndarray) -> np.ndarray:
    hf = fit.har[cadence]
    return big_s * np.exp(predict_linear(hf.beta, x_b1)) * hf.smear
