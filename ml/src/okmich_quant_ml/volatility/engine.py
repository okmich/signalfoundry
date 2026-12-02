"""``VolConfig`` and ``VolEngine``: one engine and one code path for research and live.

``fit`` learns a frozen ``VolState`` at a refit anchor; ``forecast`` and ``target`` read it; ``walk_forward`` is the
same calls in a loop over the refit grid and the only research entry point; ``monitor`` scores what was issued. The
forecasters are F1 (HAR seasonal), F2 (ridge on B3, pooled over the pool symbols) and F3 (ridge on B3, own symbol); the
books are V1 (daily or weekly decisions) and the band books V2 and V3 (``books.py``).

Time contract (spec §4.7):
- A bar is stamped at its open and closes an hour later. ``fit(as_of)`` reads only bars closed by ``as_of``, and
  ``forecast(at)`` forecasts from the latest bar closed by ``at``, so a bar still forming is never read.
- The forecast for bar t uses the state of the latest anchor at or before t, in live and in walk-forward alike. The bar
  that closes at an anchor is still forecast by the state before it, which is why the engine holds the previous state.
- A state older than two refit periods (56 days on the default grid) at the decision time raises
  ``StaleStateError``; walk-forward never uses a state older than one period, so it never uses one live would refuse.
- A forecast that comes out non-finite (too little history before the bar) is a failure of that symbol, not a NaN row.
- Ridge calendar coverage is decided per forecast time: an origin whose inputs the release calendar does not cover
  falls back (or fails) alone, so extending a run never changes earlier forecasts and ``emitted`` only feeds the
  surprise.
- ``fit`` keeps the two latest anchors among the held states and the new fit: a fit after the held state makes that
  state the previous one, a fit at a held anchor replaces it, and a fit between the two held anchors replaces the
  previous state. A fit before the previous state raises ``ValueError``.
- One symbol never stops the others. A refit records each symbol it cannot fit, and why, in ``VolState.skipped``
  (``ridge_skipped`` for the ridge models); ``fit`` raises ``PanelError`` only when no symbol can be fitted.
  ``forecast`` returns the symbols it could forecast and puts each other symbol's error in ``VolForecast.failed``; it
  raises (the first symbol's error) only when no symbol could be forecast.
- Ridge α (spec §3.4) is tuned at every ``retune_every``-th anchor of the grid and reused until the next: from a held
  state of the same cycle, else tuned again at the cycle's first anchor, so the α of an anchor never depends on where a
  run started (live = walk-forward).
- A ridge forecast needs the calendar's holidays and releases, covering its inputs (``CalendarCoverageError``), and the
  factor basket's panels (``PoolError``). With ``Fallback.AUTO`` either failure, or a ridge model the refit could not
  fit, gives the F1 forecast for that symbol and horizon, with ``model`` and ``reason`` saying so; ``Fallback.RAISE``
  fails the symbol instead. A refit raises both errors: it is an operator action.
- ``surprise`` at t is RV_t over the 1-step forecast actually emitted at the previous kept bar, and only when that
  forecast was for t (``next_bar``: under ``NextBars.SCHEDULE`` the next scheduled bar, which a gap can make another
  bar). Live passes the previous call's result as ``emitted``, so a closure added afterwards cannot rewrite it; without
  it, the previous bar's forecast is recomputed from the state live for it. ``walk_forward`` fits the anchor before its
  first window too, only to issue that forecast for the first bar.
- ``walk_forward`` also returns ``realised``, V_{t,h} over the same bars the forecast covers: the next h scheduled bars
  (NaN when any of them is missing from the panel) or, under ``NextBars.PANEL``, the next h kept rows. Live forecasts
  carry no outcome.
- A book's σ*² is measured at the first refit that books the symbol and carried after it: each refit takes it from the
  latest of the two states before it (live: the held states) that holds it, and measures it again only when neither
  does. Live and walk-forward follow the same rule.
- The ridge monitor's pauses apply to the live calls (``forecast``, ``target``) only; ``walk_forward`` ignores them, so
  a research run never depends on a live engine's monitor (decision D6: research reports the flag only).
"""
from __future__ import annotations

import enum
import hashlib
import json
import os
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType

import numpy as np
import pandas as pd

from okmich_quant_core.market_session import NEW_YORK, to_utc
from okmich_quant_ml.volatility.books import (WEEK, BookConfig, BookKind, BookTargets, Cadence, SpanForecaster,
                                              TargetMode, band_path, cost_rate, decision_rows, decisions_per_year,
                                              fit_span_har, fit_span_ridge, simulate, span_ridge_rows, span_sum,
                                              span_window, target_variance, week_events, weekly, weights, with_gap)
from okmich_quant_ml.volatility.calendar import NO_CALENDAR, HolidayDates, MarketCalendar, ReleaseCalendar
from okmich_quant_ml.volatility.clock import HOUR_CLOCK
from okmich_quant_ml.volatility.errors import (CalendarCoverageError, PanelError, PoolError, StaleDataError,
                                               StaleStateError, StateMismatchError, VolError)
from okmich_quant_ml.volatility.forecasters import (MIN_TRAIN_WEEKS, RIDGE_HORIZONS, Horizon, RidgeModel, SymbolFit,
                                                    calibration, deseasonalised, fit_ridge, fit_symbol, forward_sum,
                                                    har_features, predict_linear, with_smear)
from okmich_quant_ml.volatility.inputs import (B3_COLUMNS, B3_INPUTS, CLASS_COLUMNS, CROSS_SPAN, NO_BAR, CrossFactor,
                                               b3_matrix, basket_star, class_dummies, cross_factor_series, next_rows,
                                               ridge_rows)
from okmich_quant_ml.volatility.instruments import FXPIG_BASKET, FXPIG_INSTRUMENTS, FXPIG_POOL, Instrument
from okmich_quant_ml.volatility.monitors import (BOOK_Q_BAND, FLAG_COLUMNS, REFIT_FLAG_AGE, RIDGE_MIN_SPAN,
                                                 RIDGE_QLIKE_RATIO, RIDGE_WINDOW, Action, ForecastLog, Monitor,
                                                 MonitorReport, book_q, ridge_ratio, scored_span)
from okmich_quant_ml.volatility.profile import SeasonalProfile
from okmich_quant_ml.volatility.schedule import (ANCHOR_ORIGIN, HOUR, REFIT_DAYS, TRAIN_MONTHS, NextBars, ScheduleGrid,
                                                 anchors, due_anchor, grid_anchor, grid_index, previous_anchor,
                                                 train_start)
from okmich_quant_ml.volatility.state import POOLED, VolState, saved_states

RETUNE_EVERY = 3
LOAD_ATTEMPTS = 3                                 # a load re-lists the snapshots when a concurrent save removed one
STAR_HISTORY = pd.Timedelta(days=14)              # basket history read before a refit's training window
FORECAST_COLUMNS = ["symbol", "bar", "horizon", "variance", "vol", "expected", "rv_star", "surprise", "model", "reason",
                    "available_at", "next_bar", "variance_f1", "variance_ridge"]


class ForecasterKind(enum.StrEnum):
    HAR_SEASONAL = "har_seasonal"
    RIDGE_POOLED = "ridge_pooled"
    RIDGE_OWN = "ridge_own"


RIDGE_KINDS = frozenset({ForecasterKind.RIDGE_POOLED, ForecasterKind.RIDGE_OWN})


class Fallback(enum.StrEnum):
    RAISE = "raise"
    AUTO = "auto"                                 # fall back to HAR seasonal


@dataclass(frozen=True)
class VolConfig:
    symbols: tuple[str, ...]
    forecaster: Mapping[str, Mapping[Horizon, ForecasterKind]] = field(default_factory=dict)
    instruments: Mapping[str, Instrument] = field(default_factory=lambda: FXPIG_INSTRUMENTS)
    horizons: tuple[Horizon, ...] = (Horizon.H1, Horizon.H4, Horizon.DAY)
    pool: tuple[str, ...] = FXPIG_POOL               # the pooled fit (F2)
    basket: tuple[str, ...] = FXPIG_BASKET           # the cross-asset factor (B3, F2 and F3)
    train_months: int = TRAIN_MONTHS
    refit_days: int = REFIT_DAYS
    retune_every: int = RETUNE_EVERY
    next_bars: NextBars = NextBars.SCHEDULE
    anchor_origin: pd.Timestamp = ANCHOR_ORIGIN       # the refit grid: anchor_origin + k * refit_days
    max_missing_hours: int = 2                        # scheduled hours a live forecast tolerates without a bar
    fallback: Fallback = Fallback.AUTO
    book: BookConfig | Mapping[str, BookConfig] | None = BookConfig()   # one for every symbol, per symbol, or none

    def __post_init__(self) -> None:
        if not self.symbols or len(set(self.symbols)) != len(self.symbols):
            raise ValueError("symbols must be a non-empty tuple of distinct names")
        missing = [s for s in self.symbols if s not in self.instruments]
        if missing:
            raise ValueError(f"no Instrument for {missing}")
        if not self.horizons or any(not isinstance(h, Horizon) for h in self.horizons):
            raise ValueError("horizons must be Horizon members")
        if self.train_months < 1 or self.refit_days < 1 or self.retune_every < 1:
            raise ValueError("train_months, refit_days and retune_every must be positive")
        if not isinstance(self.next_bars, NextBars) or not isinstance(self.fallback, Fallback):
            raise ValueError("next_bars and fallback must be NextBars and Fallback members")
        if self.anchor_origin.tz is None:
            raise ValueError("anchor_origin must be timezone-aware")
        if self.max_missing_hours < 0:
            raise ValueError("max_missing_hours must be non-negative")
        object.__setattr__(self, "pool", tuple(self.pool))
        object.__setattr__(self, "basket", tuple(self.basket))
        unknown = sorted(str(k) for k in self.forecaster if k not in self.symbols)
        if unknown:
            raise ValueError(f"forecaster is keyed by symbol ({{symbol: {{horizon: kind}}}}); {unknown} are not among "
                             f"the symbols")
        chosen = {s: {Horizon(h): ForecasterKind(k) for h, k in self.forecaster.get(s, {}).items()}
                  for s in self.symbols}
        for s, by_h in chosen.items():
            for h in self.horizons:
                by_h.setdefault(h, ForecasterKind.HAR_SEASONAL)
            extra = sorted(str(h) for h in by_h if h not in self.horizons)
            if extra:
                raise ValueError(f"{s}: forecasters set for {extra}, which are not among the horizons")
            if ForecasterKind.RIDGE_POOLED in by_h.values() and s not in self.pool:
                raise ValueError(f"{s}: the pooled ridge (F2) needs the symbol in the pool")
        object.__setattr__(self, "forecaster", MappingProxyType({s: MappingProxyType(v) for s, v in chosen.items()}))
        books = ({} if self.book is None else {s: self.book for s in self.symbols} if isinstance(self.book, BookConfig)
                 else dict(self.book))
        unknown = sorted(set(books) - set(self.symbols))
        if unknown:
            raise ValueError(f"books for symbols outside the config: {unknown}")
        for s, b in books.items():
            if not isinstance(b, BookConfig):
                raise TypeError(f"{s}: a book must be a BookConfig")
            b.check(self.instruments[s])
            if b.forecaster is SpanForecaster.RIDGE_POOLED and s not in self.pool:
                raise ValueError(f"{s}: the pooled ridge band book (V3) needs the symbol in the pool")
        object.__setattr__(self, "book", MappingProxyType(books))
        if self.uses_ridge:
            for name, group in (("pool", self.pool), ("basket", self.basket)):
                if len(set(group)) != len(group) or any(s not in self.instruments for s in group):
                    raise ValueError(f"the {name} must be distinct symbols with an Instrument each")
        object.__setattr__(self, "instruments", MappingProxyType(dict(self.instruments)))

    @classmethod
    def default(cls, symbols: Iterable[str], **kwargs) -> "VolConfig":
        """The spec's default use (§4.2, §7): ridge at 1h and 4h, F2 on the non-crypto pool symbols and F3 on crypto
        and on symbols outside the pool; F1 next day. A symbol whose ridge model cannot be fitted yet (under 4 weeks of
        bars) gets F1 under ``Fallback.AUTO``."""
        if "forecaster" in kwargs:
            raise ValueError("default() chooses the forecasters; pass forecaster= to VolConfig itself to choose them")
        symbols = tuple(symbols)
        instruments = kwargs.get("instruments", FXPIG_INSTRUMENTS)
        missing = [s for s in symbols if s not in instruments]
        if missing:
            raise ValueError(f"no Instrument for {missing}")
        pool = tuple(kwargs.get("pool", FXPIG_POOL))
        horizons = tuple(kwargs.get("horizons", (Horizon.H1, Horizon.H4, Horizon.DAY)))
        forecaster = {}
        for s in symbols:
            kind = (ForecasterKind.RIDGE_OWN if instruments[s].is_crypto or s not in pool
                    else ForecasterKind.RIDGE_POOLED)
            forecaster[s] = {h: kind for h in (Horizon.H1, Horizon.H4) if h in horizons}
        return cls(symbols=symbols, forecaster=forecaster, **kwargs)

    def ridge_kinds(self, symbol: str) -> dict[Horizon, ForecasterKind]:
        """The symbol's horizons that use a ridge forecaster."""
        return {h: k for h, k in self.forecaster[symbol].items() if k in RIDGE_KINDS}

    @property
    def max_state_age(self) -> pd.Timedelta:
        """The oldest a state may be at a forecast: two refit periods."""
        return pd.Timedelta(days=2 * self.refit_days)

    @property
    def uses_ridge(self) -> bool:
        """F2, F3 or the pooled span ridge (V3): the models that need the calendar, the basket and the pool."""
        return any(self.ridge_kinds(s) for s in self.symbols) or self.uses_span_ridge

    @property
    def uses_span_ridge(self) -> bool:
        return any(b.forecaster is SpanForecaster.RIDGE_POOLED for b in self.book.values())

    def span_ridge_cadences(self) -> tuple[Cadence, ...]:
        return tuple(dict.fromkeys(b.cadence for b in self.book.values()
                                   if b.forecaster is SpanForecaster.RIDGE_POOLED))

    @property
    def uses_pooled(self) -> bool:
        return any(ForecasterKind.RIDGE_POOLED in self.forecaster[s].values() for s in self.symbols)

    @property
    def own_symbols(self) -> tuple[str, ...]:
        return tuple(s for s in self.symbols if ForecasterKind.RIDGE_OWN in self.forecaster[s].values())

    def digest(self) -> str:
        """Hash of every setting a fitted state depends on, the instrument definitions included."""
        named = set(self.symbols) | (set(self.pool) | set(self.basket) if self.uses_ridge else set())
        payload = {"symbols": list(self.symbols), "horizons": [str(h) for h in self.horizons],
                   "forecaster": {s: {str(h): str(k) for h, k in v.items()} for s, v in self.forecaster.items()},
                   "instruments": {s: self.instruments[s].to_record() for s in sorted(named)},
                   "train_months": self.train_months, "refit_days": self.refit_days,
                   "anchor_origin": self.anchor_origin.tz_convert("UTC").isoformat()}
        if self.uses_ridge:
            payload |= {"pool": list(self.pool), "basket": list(self.basket), "retune_every": self.retune_every}
        if self.book:
            payload["book"] = {s: b.to_record() for s, b in self.book.items()}
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]


@dataclass(frozen=True)
class VolForecast:
    """One row per symbol × bar × horizon (spec §4.5); ``walk_forward`` adds ``realised`` (V_{t,h}). ``model`` is the
    forecaster that produced the row and ``reason`` why it is not the configured one (empty otherwise);
    ``variance_f1`` is F1's forecast for the same row and ``variance_ridge`` the configured ridge's (NaN where none
    could be made; still made while the ridge monitor has the symbol on F1): the ridge monitor scores one against the
    other. ``failed`` maps each configured symbol without rows to the error that stopped it (``StaleDataError`` for a
    stopped feed, ``PanelError`` for no panel, no closed bar or no fit, ...)."""

    frame: pd.DataFrame
    failed: Mapping[str, VolError] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "failed", MappingProxyType(dict(self.failed)))

    def wide(self, column: str = "variance") -> pd.DataFrame:
        return self.frame.pivot_table(index=["symbol", "bar"], columns="horizon", values=column, observed=True)

    def features(self) -> pd.DataFrame:
        """The columns a strategy joins, indexed by ``available_at`` and sorted by it across symbols, ready for
        ``pd.merge_asof(..., left_index=True, right_index=True, by="symbol")`` (backward)."""
        wide = self.frame.pivot_table(index=["symbol", "available_at"], columns="horizon", values="variance",
                                      observed=True)
        wide.columns = [f"var_{c}" for c in wide.columns]
        extra = self.frame.drop_duplicates(["symbol", "available_at"]).set_index(["symbol", "available_at"])
        out = wide.join(extra[["expected", "rv_star", "surprise"]]).reset_index()
        return out.sort_values(["available_at", "symbol"], kind="stable").set_index("available_at")


BOOK_COLUMNS = ["symbol", "bar", "target_w", "held_w", "trade", "forecast", "target_var", "model", "reason"]


@dataclass(frozen=True)
class BookDecision:
    """One row per booked symbol (spec §4.5): the weight to hold from the next bar (``target_w``), the weight held now,
    whether to trade, the span forecast and σ*² behind it, the span model used and why not the configured one."""

    frame: pd.DataFrame
    failed: Mapping[str, VolError] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "failed", MappingProxyType(dict(self.failed)))


@dataclass(frozen=True)
class WalkForward:
    """``book``: per symbol and bar, the weight held, P&L, variance (with the weekend gap), cost and |Δw|; ``weekly``:
    per symbol and week, realised variance, q, tracking loss, P&L, cost, net and turnover; ``decisions``: every
    decision or check, its target, the weight held after it and whether it traded."""

    forecasts: VolForecast
    states: tuple[VolState, ...]
    book: pd.DataFrame = field(default_factory=pd.DataFrame)
    weekly: pd.DataFrame = field(default_factory=pd.DataFrame)
    decisions: pd.DataFrame = field(default_factory=pd.DataFrame)


@dataclass(frozen=True)
class _Ridge:
    """What a block needs to forecast some horizons with ridge."""

    state: VolState
    kinds: Mapping[Horizon, ForecasterKind]
    holidays: HolidayDates
    releases: ReleaseCalendar
    cross: CrossFactor
    strict: bool                     # Fallback.RAISE: an origin the calendar does not cover fails the symbol


@dataclass(frozen=True)
class _Block:
    """Forecasts for the contiguous panel rows ``positions`` from one state."""

    positions: np.ndarray
    bars: pd.DatetimeIndex
    variance: dict[Horizon, np.ndarray]
    variance_f1: dict[Horizon, np.ndarray]
    variance_ridge: dict[Horizon, np.ndarray]
    realised: dict[Horizon, np.ndarray]
    expected: np.ndarray
    rv_star: np.ndarray
    rv: np.ndarray
    target: np.ndarray               # the bar each 1-step forecast is for (UTC ns; NO_BAR when unknown)
    model: dict[Horizon, np.ndarray]
    reason: dict[Horizon, np.ndarray]


def _next_opens(idx: pd.DatetimeIndex, rows: np.ndarray, bars: pd.DatetimeIndex, mode: NextBars,
                grid: ScheduleGrid | None, k: int) -> np.ndarray:
    """(len(rows), k) opens of the next k bars after each row: scheduled bars, or the next rows of ``idx``."""
    if mode is NextBars.SCHEDULE:
        return grid.next_opens(bars, k)
    return next_rows(idx, k)[rows]


def _block(symbol: str, panel: pd.DataFrame, inst: Instrument, fit: SymbolFit, p0: int, p1: int,
           horizons: tuple[Horizon, ...], mode: NextBars, grid: ScheduleGrid | None, with_realised: bool,
           ridge: _Ridge | None = None, reason: Mapping[Horizon, str] | None = None,
           rv_grid: np.ndarray | None = None, paused: str | None = None) -> _Block:
    """Forecasts for ``symbol`` (the config's key) on panel rows [p0, p1); the inputs read the week of rows before p0.
    F1 for every horizon, replaced by ridge on the horizons ``ridge`` names at each origin the release calendar covers;
    with ``paused`` (the ridge monitor's reason) the ridge is still made but F1 is issued.
    ``rv_grid``: the panel's RV on the schedule grid, aligned once per symbol (walk-forward scoring)."""
    week, day = inst.bars_per_week, inst.bars_per_day
    h_max = max(h.bars(inst) for h in horizons)
    lo = max(0, p0 - week - 1)
    hi = min(len(panel), p1 + max(h_max, day) + 1)
    x, s, rv_star = deseasonalised(panel, fit, lo, hi, inst)
    idx = panel.index[lo:hi].as_unit("ns")
    rv = panel["rv"].to_numpy(dtype=np.float64)[lo:hi]
    rows = np.arange(p0 - lo, p1 - lo)
    bars = idx[rows]
    xa = x[rows]
    if mode is NextBars.SCHEDULE:
        g0 = int(grid.grid.searchsorted(bars[0], side="right"))
        g1 = min(len(grid.grid), int(grid.grid.searchsorted(bars[-1], side="right")) + h_max)
        s_grid = np.full(len(grid.grid), np.nan)                      # the profile over this block's bars only
        s_grid[g0:g1] = fit.profile.expected({k: v[g0:g1] for k, v in grid.clock.items()})
        if with_realised and rv_grid is None:
            rv_grid = grid_rv(panel, grid)
        target = grid.next_bar(bars)
    else:
        s_series, rv_series = pd.Series(s, index=idx), pd.Series(rv, index=idx)
        nxt = rows + 1
        target = np.where(nxt < len(idx), idx.asi8[np.minimum(nxt, len(idx) - 1)], NO_BAR)
    variance, realised, big = {}, {}, {}
    for hz in horizons:
        h = hz.bars(inst)
        if mode is NextBars.SCHEDULE:
            big[hz] = grid.sum_next(s_grid, bars, h)
            if with_realised:
                realised[hz] = grid.sum_next(rv_grid, bars, h)
        else:
            big[hz] = forward_sum(s_series, h).to_numpy()[rows]
            if with_realised:
                realised[hz] = forward_sum(rv_series, h).to_numpy()[rows]
        hf = fit.har[hz]
        variance[hz] = big[hz] * np.exp(predict_linear(hf.beta, xa)) * hf.smear
    n = len(rows)
    variance_f1 = dict(variance)
    variance_ridge = {hz: np.full(n, np.nan) for hz in horizons}
    model = {hz: np.full(n, str(ForecasterKind.HAR_SEASONAL), dtype=object) for hz in horizons}
    reasons = {hz: np.full(n, (reason or {}).get(hz, ""), dtype=object) for hz in horizons}
    if ridge is not None and ridge.kinds:
        ahead = _next_opens(idx, rows, bars, mode, grid, day)
        covered, why = _covered(bars, ahead, ridge.releases, ridge.holidays)
        if ridge.strict and not covered.all():
            raise CalendarCoverageError(f"{symbol}: {why[~covered][0]}")
        nxt = np.full((len(idx), day), NO_BAR, dtype=np.int64)
        nxt[rows[covered]] = ahead[covered]
        now, day_mean = ridge.cross.at(idx)
        b3 = b3_matrix(panel.iloc[lo:hi], s, fit.floor_star, inst, nxt, ridge.holidays, ridge.releases, now,
                       day_mean, x)[rows]
        predicted = {}
        for hz, kind in ridge.kinds.items():
            if kind not in predicted:
                m = ridge.state.own[symbol] if kind is ForecasterKind.RIDGE_OWN else ridge.state.pooled
                xx = b3 if kind is ForecasterKind.RIDGE_OWN else np.c_[b3, class_dummies(inst, len(b3))]
                predicted[kind] = (m.predict(xx), m.smear[symbol])
            pred, smear = predicted[kind]
            j = RIDGE_HORIZONS.index(hz)
            variance_ridge[hz] = np.where(covered, big[hz] * np.exp(pred[:, j]) * smear[j], np.nan)
            reasons[hz] = np.where(covered, reasons[hz], f"{kind} unavailable, F1 used: " + why)
            if paused is None:
                variance[hz] = np.where(covered, variance_ridge[hz], variance[hz])
                model[hz] = np.where(covered, str(kind), model[hz])
            else:
                reasons[hz] = np.where(covered, f"{kind} paused, F1 used: {paused}", reasons[hz])
    return _Block(np.arange(p0, p1), bars, variance, variance_f1, variance_ridge, realised, s[rows], rv_star[rows],
                  rv[rows], target, model, reasons)


def grid_rv(panel: pd.DataFrame, grid: ScheduleGrid) -> np.ndarray:
    """The panel's RV on the schedule grid (NaN where a scheduled bar is missing from the panel)."""
    rv = pd.Series(panel["rv"].to_numpy(dtype=np.float64), index=panel.index.as_unit("ns"))
    return rv.reindex(grid.grid).to_numpy()


def _measure_targets(gap: pd.DataFrame, inst: Instrument, book: BookConfig, at: pd.Timestamp) -> BookTargets:
    """σ*² of the book's span and of the weekly yardstick at ``at``: the mean span variance over the 12 months before
    it, or the desk's annual target per decision (decisions counted over those 12 months)."""
    cadences = tuple(dict.fromkeys((book.cadence, Cadence.WEEKLY)))
    if book.target is TargetMode.TRAILING_12M:
        variance = {c: target_variance(gap, inst, c, at) for c in cadences}
    else:
        variance = {c: book.target_annual_vol ** 2 / max(decisions_per_year(gap.index, inst, c, at), 1.0)
                    for c in cadences}
    return BookTargets(variance, at)


PANEL_COLUMNS = ("rv", "dst", "ny_hour", "weekday", "week_open", "day")      # what F1 and the profile read


def _panel_problem(panel: pd.DataFrame | None, ridge: bool) -> str | None:
    """Why ``panel`` cannot be used (missing, empty, without the columns F1 or B3 read, an index that is not
    timezone-aware, sorted and unique, or an rv that is not finite), or None."""
    if panel is None:
        return "no panel"
    if len(panel) == 0:
        return "the panel is empty"
    needed = PANEL_COLUMNS + (B3_INPUTS if ridge else ())
    missing = sorted({c for c in needed if c not in panel.columns})
    if missing:
        return f"the panel lacks {missing} (build it with hourly_panel)"
    idx = panel.index
    if not isinstance(idx, pd.DatetimeIndex) or idx.tz is None:
        return "the panel needs a timezone-aware DatetimeIndex"
    if not idx.is_monotonic_increasing or idx.has_duplicates:
        return "the panel's bars must be sorted and unique"
    bad = ~np.isfinite(panel["rv"].to_numpy(dtype=np.float64))
    if bad.any():
        return f"the panel's rv is not finite at {idx[int(np.argmax(bad))]} (build it with hourly_panel)"
    return None


def _covered(bars: pd.DatetimeIndex, ahead: np.ndarray, releases: ReleaseCalendar, holidays: HolidayDates,
             until_at_least: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Per origin: whether the calendars cover its inputs (releases up to the end of its next-bars window, or
    ``until_at_least``, every New York month in between fetched, holiday dates for those years), and why not."""
    present = np.where(ahead != NO_BAR, ahead, np.iinfo(np.int64).min)
    last = present.max(axis=1)
    until = np.where(last != np.iinfo(np.int64).min, last + HOUR.value, bars.asi8)
    if until_at_least is not None:
        until = np.maximum(until, until_at_least)
    covered, why = releases.covers(bars.asi8, until)
    years = (until + pd.Timedelta(days=1).value).astype("datetime64[ns]").astype("datetime64[Y]").astype(np.int64)
    years += 1970
    first_years = bars.asi8.astype("datetime64[ns]").astype("datetime64[Y]").astype(np.int64) + 1970
    in_years = (first_years >= holidays.first_year) & (years <= holidays.last_year)
    why = np.where(covered & ~in_years, f"holiday dates cover {holidays.first_year}-{holidays.last_year}", why)
    return covered & in_years, why


DATETIME_COLUMNS = ("bar", "available_at", "next_bar")


def _frame(parts: list[dict[str, np.ndarray]]) -> pd.DataFrame:
    """One frame from several symbols' ``_assemble`` columns, joined once (the time columns are UTC nanoseconds)."""
    columns = {c: np.concatenate([p[c] for p in parts]) for c in parts[0]}
    for c in DATETIME_COLUMNS:
        columns[c] = pd.DatetimeIndex(columns[c].view("datetime64[ns]")).tz_localize("UTC")
    return pd.DataFrame(columns)


def _assemble(symbol: str, blocks: list[_Block], horizons: tuple[Horizon, ...], lead: int, with_realised: bool,
              seed: tuple[float, int] | None = None) -> dict[str, np.ndarray]:
    """The long columns of ``blocks`` (ascending, contiguous panel rows) without their first ``lead`` rows, with
    ``surprise`` from the 1-step forecast emitted at the previous row when it was for this bar. ``seed`` is the
    (variance, next bar) of the 1-step forecast emitted at the row before the first block row. ``_frame`` joins them."""
    pos = np.concatenate([b.positions for b in blocks])
    bar_ns = np.concatenate([b.bars.asi8 for b in blocks])
    rv = np.concatenate([b.rv for b in blocks])
    target = np.concatenate([b.target for b in blocks])
    surprise = np.full(len(pos), np.nan)
    if Horizon.H1 in horizons:
        h1 = np.concatenate([b.variance[Horizon.H1] for b in blocks])
        k = np.arange(1, len(pos))
        ok = (pos[k - 1] == pos[k] - 1) & (target[k - 1] == bar_ns[k])
        surprise[k[ok]] = rv[k[ok]] / h1[k[ok] - 1]
        if seed is not None and seed[1] == bar_ns[0]:
            surprise[0] = rv[0] / seed[0]
    n, k_h = len(pos) - lead, len(horizons)

    def per_horizon(get) -> np.ndarray:
        return np.concatenate([np.concatenate([get(b, hz) for b in blocks])[lead:] for hz in horizons])

    variance = per_horizon(lambda b, hz: b.variance[hz])
    bar = np.tile(bar_ns[lead:], k_h)
    columns = {"symbol": np.full(n * k_h, symbol, dtype=object),
               "bar": bar,
               "horizon": np.repeat(np.array([str(hz) for hz in horizons], dtype=object), n),
               "variance": variance, "vol": np.sqrt(variance),
               "expected": np.tile(np.concatenate([b.expected for b in blocks])[lead:], k_h),
               "rv_star": np.tile(np.concatenate([b.rv_star for b in blocks])[lead:], k_h),
               "surprise": np.tile(surprise[lead:], k_h),
               "model": per_horizon(lambda b, hz: b.model[hz]),
               "reason": per_horizon(lambda b, hz: b.reason[hz]),
               "available_at": bar + HOUR.value,
               "next_bar": np.tile(target[lead:], k_h),                       # NO_BAR is NaT
               "variance_f1": per_horizon(lambda b, hz: b.variance_f1[hz]),
               "variance_ridge": per_horizon(lambda b, hz: b.variance_ridge[hz])}
    if with_realised:
        columns["realised"] = per_horizon(lambda b, hz: b.realised[hz])
    return columns


@dataclass(frozen=True)
class _RidgePart:
    basket_profiles: dict[str, SeasonalProfile]
    own: dict[str, RidgeModel]
    pooled: RidgeModel | None
    skipped: dict[str, str]
    coverage_end: pd.Timestamp
    span_ridge: dict[Cadence, RidgeModel] = field(default_factory=dict)
    span_basket: dict[str, SeasonalProfile] = field(default_factory=dict)


@dataclass(frozen=True)
class _Alphas:
    """α carried from the cycle's tuning: per symbol for F3, per horizon for F2, per cadence for the span ridge (a
    missing entry is tuned)."""

    own: Mapping[str, Mapping[Horizon, float]]
    pooled: Mapping[Horizon, float] | None
    span: Mapping[Cadence, float] = field(default_factory=dict)


class _CrossCache:
    """The basket's RV* per state over one span, and the cross-asset factor variants built from it, shared by every
    symbol of a call (a symbol's factor leaves the symbol out when it is in the basket)."""

    def __init__(self, panels: Mapping[str, pd.DataFrame], start: pd.Timestamp, end: pd.Timestamp,
                 gap: bool = False):
        self.panels, self.start, self.end, self.gap = panels, start, end, gap
        self._star: dict[int, dict[str, pd.Series]] = {}
        self._factor: dict[tuple[int, str | None, int], CrossFactor] = {}

    def factor(self, state: VolState, own: str, bars_per_day: int) -> CrossFactor:
        """``gap``: the books' factor, on the gap panels and the basket's gap profiles."""
        sid = id(state)
        if sid not in self._star:
            profiles = state.span_basket if self.gap else state.basket_profiles
            self._star[sid] = basket_star(self.panels, profiles, self.start, self.end)
        star = self._star[sid]
        key = (sid, own if own in star else None, bars_per_day)
        if key not in self._factor:
            self._factor[key] = cross_factor_series(own, star, bars_per_day)
        return self._factor[key]


class VolEngine:
    """Holds the live state and the one before it (the bar closing at an anchor is still the earlier state's)."""

    def __init__(self, config: VolConfig, state: VolState | None = None, previous: VolState | None = None):
        if previous is not None and (state is None or previous.anchor >= state.anchor):
            raise ValueError("previous must be a state anchored before state")
        for st in (state, previous):
            if st is not None:
                _check_attachable(config, st)
        self.config = config
        self.state = state
        self.previous = previous
        self._unsaved: tuple[VolState, ...] = ()        # held states fit() made that save() has not written yet
        self.paused: Mapping[str, pd.Timestamp] = MappingProxyType({})   # symbols on F1 by the ridge monitor

    def _holding(self, state: VolState, previous: VolState | None, new: VolState) -> "VolEngine":
        """An engine holding ``state`` and ``previous``; ``new`` (just fitted) and every held state not saved yet are
        written by its next ``save``."""
        engine = VolEngine(self.config, state, previous)
        engine._unsaved = tuple(st for st in (previous, state)
                                if st is not None and (st is new or any(st is u for u in self._unsaved)))
        engine.paused = self.paused
        return engine

    # -- refit ----------------------------------------------------------------------------------------------------
    def _fit_at(self, panels: Mapping[str, pd.DataFrame], anchor: pd.Timestamp, calendar: MarketCalendar,
                donors: tuple[VolState | None, ...] = (), record_ridge_errors: bool = False,
                carried: Mapping[str, BookTargets] | None = None) -> VolState:
        """The state at ``anchor``: a fit for every symbol that supports one, the reason for every other symbol, and
        the ridge models the config uses. ``donors``: held states whose α a non-retune anchor may reuse.
        ``record_ridge_errors``: a calendar or pool error of the ridge refit goes in ``ridge_skipped`` (its forecasts
        then fall back to F1) instead of raising. ``carried``: the book targets σ*² to keep, by symbol (the others are
        measured at ``anchor``)."""
        cfg = self.config
        fits, skipped = {}, {}
        for s in cfg.symbols:
            problem = _panel_problem(panels.get(s), bool(cfg.ridge_kinds(s)))
            if problem is not None:
                skipped[s] = problem
                continue
            try:
                f = fit_symbol(panels[s], cfg.instruments[s], anchor, cfg.horizons, cfg.train_months)
            except (PanelError, np.linalg.LinAlgError) as exc:
                skipped[s] = str(exc)
                continue
            if f is None:
                skipped[s] = f"under {MIN_TRAIN_WEEKS} weeks of training bars"
            else:
                fits[s] = f
        index = grid_index(anchor, cfg.refit_days, cfg.anchor_origin)
        ridge = {}
        if cfg.uses_ridge:
            try:
                alphas = self._alphas(panels, anchor, index, calendar, donors)
                part = self._ridge_at(panels, anchor, calendar, fits, alphas)
                ridge = {"basket_profiles": part.basket_profiles, "own": part.own, "pooled": part.pooled,
                         "ridge_skipped": part.skipped, "coverage_end": part.coverage_end,
                         "span_ridge": part.span_ridge, "span_basket": part.span_basket}
            except (CalendarCoverageError, PoolError) as exc:
                if not record_ridge_errors:
                    raise
                why = f"the ridge refit failed: {exc}"
                failed = {s: why for s in cfg.own_symbols} | ({POOLED: why} if cfg.uses_pooled else {})
                ridge = {"ridge_skipped": failed}
        span, book_skipped, targets = self._books_at(panels, anchor, carried or {})
        return VolState(anchor, train_start(anchor, cfg.train_months), index, cfg.digest(), fits, skipped=skipped,
                        span=span, targets=targets, book_skipped=book_skipped, **ridge)

    def _books_at(self, panels: Mapping[str, pd.DataFrame], anchor: pd.Timestamp,
                  carried: Mapping[str, BookTargets]) -> tuple[dict, dict, dict]:
        """Each booked symbol's span model on its gap panel, and its targets σ*²: ``carried``'s, else measured at
        ``anchor`` (the 12 months before it, or the desk's annual target per decision)."""
        cfg = self.config
        span, skipped, targets = {}, {}, {}
        for s, book in cfg.book.items():
            problem = _panel_problem(panels.get(s), False)
            if problem is not None:
                skipped[s] = problem
                continue
            inst, gap = cfg.instruments[s], with_gap(panels[s])
            try:
                window = span_window(gap, inst, anchor, cfg.train_months)
                if window is None:
                    skipped[s] = f"{MIN_TRAIN_WEEKS} weeks of training bars or fewer"
                    continue
                span[s] = fit_span_har(window, (book.cadence,))
                targets[s] = carried[s] if s in carried else _measure_targets(gap, inst, book, anchor)
            except (PanelError, np.linalg.LinAlgError) as exc:
                skipped[s] = str(exc)
                span.pop(s, None)
        return span, skipped, targets

    def _alphas(self, panels: Mapping[str, pd.DataFrame], anchor: pd.Timestamp, index: int, calendar: MarketCalendar,
                donors: tuple[VolState | None, ...]) -> _Alphas | None:
        """None at a retune anchor (tune everything). Else each model's α from the first anchor of the cycle at which
        it was fitted (tuned there): taken from the donor states of the cycle, and for the anchors after the latest
        donor (all the cycle's earlier anchors when there is none) by refitting there, until every model has its α.
        A model with none is tuned at ``anchor``. Walk-forward visits every anchor and needs no refit, so the α of an
        anchor does not depend on where a run or a live engine started."""
        cfg = self.config
        k = cfg.retune_every
        if index % k == 0:
            return None
        first = index - index % k
        own: dict[str, Mapping[Horizon, float]] = {}
        span: dict[Cadence, float] = {}
        pooled = None
        cycle = sorted((d for d in donors if d is not None and grid_anchor(first, cfg.refit_days, cfg.anchor_origin)
                        <= d.anchor < anchor), key=lambda d: d.anchor)

        def take(own_models, pooled_model, span_models) -> None:
            nonlocal pooled
            for s, m in own_models.items():
                own.setdefault(s, m.alphas())
            if pooled is None and pooled_model is not None:
                pooled = pooled_model.alphas()
            for c, m in span_models.items():
                span.setdefault(Cadence(c), float(m.alpha[0]))

        for d in cycle:
            take(d.own, d.pooled, d.span_ridge)

        def complete() -> bool:
            return (set(cfg.own_symbols) <= own.keys() and (pooled is not None or not cfg.uses_pooled)
                    and set(cfg.span_ridge_cadences()) <= span.keys())

        i = grid_index(cycle[-1].anchor, cfg.refit_days, cfg.anchor_origin) + 1 if cycle else first
        while i < index and not complete():
            part = self._ridge_at(panels, grid_anchor(i, cfg.refit_days, cfg.anchor_origin), calendar, {},
                                  _Alphas(dict(own), pooled, dict(span)))
            take(part.own, part.pooled, part.span_ridge)
            i += 1
        return _Alphas(own, pooled, span)

    def _ridge_at(self, panels: Mapping[str, pd.DataFrame], anchor: pd.Timestamp, calendar: MarketCalendar,
                  fits: Mapping[str, SymbolFit], alphas: _Alphas | None) -> _RidgePart:
        """The basket profiles, F3 for each configured own-ridge symbol and F2 over the pool, at ``anchor``."""
        cfg = self.config
        holidays, releases = calendar.for_ridge()
        start = train_start(anchor, cfg.train_months)
        releases.check(start, anchor)
        holidays.check(start - STAR_HISTORY, anchor + pd.Timedelta(days=7))
        needed = list(cfg.basket) + (list(cfg.pool) if cfg.uses_pooled or cfg.uses_span_ridge else [])
        absent = sorted({s for s in needed if _panel_problem(panels.get(s), True) not in (None, "the panel is empty")})
        if absent:
            raise PoolError(f"the refit at {anchor} needs panels for {absent} (factor basket or pool; missing or "
                            f"malformed)")
        closed = anchor - HOUR                               # the last bar open a refit may read: closed by the anchor
        profiles = {}
        for b in cfg.basket:
            panel = panels[b]
            if len(panel) == 0:
                continue
            rows = panel[(panel.index >= start) & (panel.index <= closed)]
            if len(rows) > MIN_TRAIN_WEEKS * cfg.instruments[b].bars_per_week:
                try:
                    profiles[b] = fits[b].profile if b in fits else SeasonalProfile.fit(rows)
                except PanelError:
                    continue
        star = basket_star(panels, profiles, start - STAR_HISTORY, closed)
        factors: dict[tuple[str | None, int], CrossFactor] = {}

        def factor(sym: str) -> CrossFactor:
            """The cross-asset factor's series without ``sym``: one per excluded basket symbol and day length."""
            key = (sym if sym in star else None, cfg.instruments[sym].bars_per_day)
            if key not in factors:
                factors[key] = cross_factor_series(sym, star, key[1])
            return factors[key]

        skipped, rows_by = {}, {}
        for s in dict.fromkeys(cfg.own_symbols + (cfg.pool if cfg.uses_pooled else ())):
            problem = _panel_problem(panels.get(s), True)
            if problem is not None:
                skipped[s] = problem
                continue
            try:
                fit = fits.get(s) or fit_symbol(panels[s], cfg.instruments[s], anchor, (), cfg.train_months)
                rows = None if fit is None else ridge_rows(panels[s], fit, anchor, cfg.train_months, star, holidays,
                                                           releases, factor(s))
            except (PanelError, np.linalg.LinAlgError) as exc:
                skipped[s] = str(exc)
                continue
            if rows is None:
                skipped[s] = f"{MIN_TRAIN_WEEKS} weeks of training bars or fewer"
            else:
                rows_by[s] = rows
        own = {}
        for s in cfg.own_symbols:
            r = rows_by.get(s)
            if r is None:
                continue
            try:
                m = fit_ridge(r.x, r.y, r.fit, r.cal, B3_COLUMNS, None if alphas is None else alphas.own.get(s))
            except (PanelError, np.linalg.LinAlgError) as exc:
                skipped[s] = str(exc)
                continue
            own[s] = with_smear(m, {s: calibration(m.predict(r.x[r.cal]), r.y[r.cal])[0]})
        pooled = None
        if cfg.uses_pooled:
            members = [s for s in cfg.pool if s in rows_by]
            try:
                if not members:
                    raise PanelError("no pool symbol has training rows")
                x = np.vstack([np.c_[rows_by[s].x, class_dummies(rows_by[s].instrument, len(rows_by[s].x))]
                               for s in members])
                y = np.vstack([rows_by[s].y for s in members])
                offsets = np.cumsum([0] + [len(rows_by[s].x) for s in members])
                fit_rows = np.concatenate([rows_by[s].fit + o for s, o in zip(members, offsets)])
                cal_rows = np.concatenate([rows_by[s].cal + o for s, o in zip(members, offsets)])
                m = fit_ridge(x, y, fit_rows, cal_rows, B3_COLUMNS + CLASS_COLUMNS,
                              None if alphas is None else alphas.pooled)
                smear = {s: calibration(m.predict(x[rows_by[s].cal + o]), y[rows_by[s].cal + o])[0]
                         for s, o in zip(members, offsets)}
                pooled = with_smear(m, smear)
            except (PanelError, np.linalg.LinAlgError) as exc:
                skipped[POOLED] = str(exc)
        span_ridge, span_basket = {}, {}
        if cfg.uses_span_ridge:
            span_ridge, span_basket = self._span_ridge_at(panels, anchor, holidays, releases, alphas, skipped)
        return _RidgePart(profiles, own, pooled, skipped, releases.coverage_end, span_ridge, span_basket)

    def _span_ridge_at(self, panels: Mapping[str, pd.DataFrame], anchor: pd.Timestamp, holidays: HolidayDates,
                       releases: ReleaseCalendar, alphas: _Alphas | None,
                       skipped: dict[str, str]) -> tuple[dict[Cadence, RidgeModel], dict[str, SeasonalProfile]]:
        """The pooled span ridge (V3) per cadence on the gap panels of the pool, with the basket's gap profiles."""
        cfg = self.config
        start, closed = train_start(anchor, cfg.train_months), anchor - HOUR
        gaps = {s: with_gap(panels[s]) for s in dict.fromkeys(cfg.pool + cfg.basket)
                if _panel_problem(panels.get(s), True) is None}
        basket = {}
        for b in cfg.basket:
            if b not in gaps:
                continue
            rows = gaps[b][(gaps[b].index >= start) & (gaps[b].index <= closed)]
            if len(rows) > MIN_TRAIN_WEEKS * cfg.instruments[b].bars_per_week:
                try:
                    basket[b] = SeasonalProfile.fit(rows)
                except PanelError:
                    continue
        star = basket_star(gaps, basket, start - STAR_HISTORY, closed)
        factors: dict[tuple[str | None, int], CrossFactor] = {}
        windows = {}
        for s in cfg.pool:
            if s not in gaps:
                continue
            try:
                w = span_window(gaps[s], cfg.instruments[s], anchor, cfg.train_months)
            except PanelError as exc:
                skipped[f"span:{s}"] = str(exc)
                continue
            if w is not None:
                windows[s] = w
        models = {}
        for c in cfg.span_ridge_cadences():
            rows_by = {}
            for s, w in windows.items():
                key = (s if s in star else None, cfg.instruments[s].bars_per_day)
                if key not in factors:
                    factors[key] = cross_factor_series(s, star, key[1])
                try:
                    rows_by[s] = span_ridge_rows(w, c, holidays, releases, factors[key])
                except PanelError as exc:
                    skipped[f"span:{s}"] = str(exc)
            try:
                if not rows_by:
                    raise PanelError("no pool symbol has a span training window")
                models[c] = fit_span_ridge(rows_by, c, None if alphas is None else alphas.span.get(c))
            except (PanelError, np.linalg.LinAlgError) as exc:
                skipped[f"span ridge {c}"] = str(exc)
        return models, basket

    def _fit_some(self, panels: Mapping[str, pd.DataFrame], anchor: pd.Timestamp, calendar: MarketCalendar,
                  donors: tuple[VolState | None, ...], carried: Mapping[str, BookTargets]) -> VolState:
        state = self._fit_at(panels, anchor, calendar, donors, carried=carried)
        if not state.fits:
            raise PanelError(f"no symbol can be fitted at {anchor}: {dict(state.skipped)}")
        return state

    def _utc(self, ts: pd.Timestamp | str | None) -> pd.Timestamp:
        """A caller's time in UTC, read by its timezone (naive: UTC); None is now."""
        if ts is None:
            return pd.Timestamp.now(tz="UTC")
        return to_utc(pd.Timestamp(ts))

    def fit(self, panels: Mapping[str, pd.DataFrame], as_of: pd.Timestamp,
            calendar: MarketCalendar | None = None) -> "VolEngine":
        """A new engine with the state fitted on the bars closed by ``as_of`` in the ``train_months`` before it (use
        a grid anchor, see ``due_anchor``). It keeps the two latest anchors among the held states and the new one: after
        the held state, the held state becomes the previous one; at a held anchor, the new fit replaces that state;
        between the previous and the held anchor, it replaces the previous state. Before the previous state it raises
        ``ValueError``. A symbol that cannot be fitted is skipped and named in ``state.skipped``; ``PanelError`` when no
        symbol can be fitted.

        The ridge forecasters need ``calendar`` (holidays and releases covering the training window) and the panels of
        the factor basket and, for F2, of the pool; ``CalendarCoverageError`` or ``PoolError`` otherwise. At an anchor
        that reuses α with no held state of its cycle, the cycle's earlier anchors are refitted to find the α, so the
        panels and the release calendar must reach 12 months before the cycle's first anchor.

        The books' σ*² is carried from the held states (the later first), whichever anchor is refitted, and measured
        only for a symbol neither holds."""
        as_of = self._utc(as_of)
        calendar = calendar or NO_CALENDAR
        held, prev = self.state, self.previous
        donors = (held, prev)
        carried = _carried_targets(held, prev)
        if held is None:
            new = self._fit_some(panels, as_of, calendar, donors, carried)
            return self._holding(new, None, new)
        if as_of > held.anchor:
            new = self._fit_some(panels, as_of, calendar, donors, carried)
            return self._holding(new, held, new)
        if as_of == held.anchor:
            new = self._fit_some(panels, as_of, calendar, (prev,), carried)
            return self._holding(new, prev, new)
        if prev is not None and as_of < prev.anchor:
            raise ValueError(f"as_of {as_of} is before both held states ({prev.anchor}, {held.anchor}); start an "
                             f"engine from the states of that time instead")
        alpha_donors = () if prev is None or as_of == prev.anchor else (prev,)
        new = self._fit_some(panels, as_of, calendar, alpha_donors, carried)
        return self._holding(held, new, new)

    def due_anchor(self, now: pd.Timestamp | None = None) -> pd.Timestamp | None:
        """The grid anchor a refit is owed for at ``now`` (default: the system clock), or None when the held state is
        already at it."""
        a = due_anchor(self._utc(now), self.config.refit_days, self.config.anchor_origin)
        return None if self.state is not None and self.state.anchor >= a else a

    def _active(self, bar: pd.Timestamp) -> VolState | None:
        """The held state live for ``bar``: the latest anchored at or before it."""
        for st in (self.state, self.previous):
            if st is not None and st.anchor <= bar:
                return st
        return None

    def _ridge(self, s: str, state: VolState, panels: Mapping[str, pd.DataFrame], calendar: MarketCalendar,
               cross: _CrossCache) -> tuple[_Ridge | None, dict[Horizon, str]]:
        """The ridge sources for ``s`` from ``state``, or, with ``Fallback.AUTO``, None and the reason per horizon
        when the calendar holds no holidays or releases, a basket panel is missing, empty or malformed, or the state
        holds no ridge model of a kind for the symbol (that kind's horizons only). Whether the calendar covers each
        origin is decided per origin, in ``_block``."""
        cfg = self.config
        kinds = cfg.ridge_kinds(s)
        if not kinds:
            return None, {}
        try:
            holidays, releases = calendar.for_ridge()
            absent = sorted(b for b in state.basket_profiles if b != s and _panel_problem(panels.get(b), True))
            if absent:
                raise PoolError(f"{s}: the cross-asset input needs the basket panels {absent} (missing, empty or "
                                f"malformed)")
        except (CalendarCoverageError, PoolError) as exc:
            if cfg.fallback is Fallback.RAISE:
                raise
            return None, {hz: f"{kind} unavailable, F1 used: {exc}" for hz, kind in kinds.items()}
        reasons = {}
        for kind in dict.fromkeys(kinds.values()):              # a missing model sends only its own horizons to F1
            try:
                if kind is ForecasterKind.RIDGE_OWN and s not in state.own:
                    raise PanelError(f"{s}: the state anchored at {state.anchor} holds no F3 fit "
                                     f"({state.ridge_skipped.get(s, 'not fitted')})")
                if kind is ForecasterKind.RIDGE_POOLED and (state.pooled is None or s not in state.pooled.smear):
                    why = state.ridge_skipped.get(POOLED) or state.ridge_skipped.get(s, "not in the pooled fit")
                    raise PanelError(f"{s}: the state anchored at {state.anchor} holds no F2 fit for it ({why})")
            except PanelError as exc:
                if cfg.fallback is Fallback.RAISE:
                    raise
                reasons |= {hz: f"{kind} unavailable, F1 used: {exc}" for hz, k in kinds.items() if k is kind}
        usable = {hz: k for hz, k in kinds.items() if hz not in reasons}
        if not usable:
            return None, reasons
        factor = cross.factor(state, s, cfg.instruments[s].bars_per_day)
        return _Ridge(state, usable, holidays, releases, factor, cfg.fallback is Fallback.RAISE), reasons

    def _block_for(self, s: str, state: VolState, panels: Mapping[str, pd.DataFrame], calendar: MarketCalendar,
                   p0: int, p1: int, mode: NextBars, grid: ScheduleGrid | None, with_realised: bool,
                   cross: _CrossCache, rv_grid: np.ndarray | None = None, live: bool = False) -> _Block:
        """``_block`` for ``s`` on rows [p0, p1) from ``state``, with the ridge sources it needs; ``live``: the ridge
        monitor's pause applies."""
        panel, inst = panels[s], self.config.instruments[s]
        ridge, reason = self._ridge(s, state, panels, calendar, cross)
        return _block(s, panel, inst, state.fits[s], p0, p1, self.config.horizons, mode, grid, with_realised, ridge,
                      reason, rv_grid, self._pause_reason(s) if live else None)

    # -- forecasts ------------------------------------------------------------------------------------------------
    def forecast(self, panels: Mapping[str, pd.DataFrame], at: pd.Timestamp | None = None,
                 calendar: MarketCalendar | None = None, emitted: VolForecast | None = None) -> VolForecast:
        """Forecasts from the latest bar closed by ``at`` (default: the system clock; a naive time is taken as UTC) for
        every configured symbol, on the trading schedule less the calendar's closures. ``calendar`` also carries the
        holidays and releases the ridge forecasters read. ``emitted`` is what an earlier call returned (live: the
        previous call, or the forecast log after a restart): ``surprise`` then divides by the 1-step forecast actually
        issued at the previous kept bar; a symbol without that row in ``emitted`` recomputes it from the state live for
        that bar.

        A symbol that cannot be forecast leaves the result and its error goes in ``failed``: ``StaleDataError`` when
        more than ``max_missing_hours`` scheduled hours have closed since its latest bar (a stopped feed),
        ``PanelError`` for no panel, no closed bar or no fit in the state, ``StateMismatchError`` or ``StaleStateError``
        when no usable state was live for its bar, and, under ``Fallback.RAISE``, the ridge errors. When no symbol can
        be forecast, the first symbol's error is raised."""
        if self.state is None:
            raise VolError("fit or load a state first")
        at = self._utc(at)
        calendar = calendar or NO_CALENDAR
        firsts = [panels[s].index[max(p - 2, 0)] for s in self.config.symbols if s in panels
                  and (p := int(panels[s].index.searchsorted(at - HOUR, side="right"))) > 0]
        cross = _CrossCache(panels, min(firsts, default=at) - CROSS_SPAN, at)
        frames, failed = [], {}
        for s in self.config.symbols:
            try:
                frames.append(self._forecast_symbol(s, panels, at, calendar, emitted, cross))
            except VolError as exc:
                failed[s] = exc
        if not frames:
            first = failed[self.config.symbols[0]]
            if len(failed) > 1:
                first.add_note("every symbol failed: " + "; ".join(f"{s}: {e}" for s, e in failed.items()))
            raise first
        return VolForecast(_frame(frames), failed)

    def _forecast_symbol(self, s: str, panels: Mapping[str, pd.DataFrame], at: pd.Timestamp, calendar: MarketCalendar,
                         emitted: VolForecast | None, cross: _CrossCache) -> dict[str, np.ndarray]:
        problem = _panel_problem(panels.get(s), bool(self.config.ridge_kinds(s)))
        if problem is not None:
            raise PanelError(f"{s}: {problem}")
        panel, inst = panels[s], self.config.instruments[s]
        idx = panel.index
        p = int(idx.searchsorted(at - HOUR, side="right"))
        if p == 0:
            raise PanelError(f"{s}: no bar closed by {at}")
        bar = idx[p - 1]
        state = self._active(bar)
        if state is None:
            raise StateMismatchError(f"{s}: no held state was live for the bar at {bar}; the held anchors are "
                                     f"{[str(st.anchor) for st in (self.state, self.previous) if st is not None]}")
        if at - state.anchor > self.config.max_state_age:
            raise StaleStateError(f"the state anchored at {state.anchor} is {at - state.anchor} old at {at} (limit "
                                  f"{self.config.max_state_age.days} days)")
        fit = state.fits.get(s)
        if fit is None:
            reason = state.skipped.get(s, "not fitted")
            raise PanelError(f"{s}: the state anchored at {state.anchor} holds no fit ({reason})")
        grid = ScheduleGrid(inst, idx[max(p - 2, 0)], max(bar, at), calendar.closures.get(s), self._ahead(inst))
        missed = int(grid.grid.searchsorted(at - HOUR, side="right") - grid.grid.searchsorted(bar, side="right"))
        if missed > self.config.max_missing_hours:
            raise StaleDataError(f"{s}: the latest closed bar opened at {bar}; {missed} scheduled hours have closed "
                                 f"since, by {at} (limit {self.config.max_missing_hours}): the feed has stopped")
        horizons = self.config.horizons

        def block(st: VolState, p0: int, p1: int) -> _Block:
            return self._block_for(s, st, panels, calendar, p0, p1, NextBars.SCHEDULE, grid, False, cross, live=True)

        seed = _emitted_h1(emitted, s, idx[p - 2]) if emitted is not None and p >= 2 else None
        if seed is not None:
            frame = _assemble(s, [block(state, p - 1, p)], horizons, 0, False, seed)
        else:
            blocks, lead, q0 = [], 0, p - 1
            if p >= 2:
                prev_state = self._active(idx[p - 2])
                if prev_state is state:
                    q0, lead = p - 2, 1
                elif prev_state is not None and s in prev_state.fits:
                    blocks.append(block(prev_state, p - 2, p - 1))
                    lead = 1
            blocks.append(block(state, q0, p))
            frame = _assemble(s, blocks, horizons, lead, False)
        bad = frame["horizon"][~np.isfinite(frame["variance"])].tolist()
        if bad:
            raise PanelError(f"{s}: the forecast for the bar at {bar} is not finite at {bad}: the inputs need a week "
                             f"of bars before the bar ({p - 1} here) and the schedule the bars of the horizon after it")
        return frame

    def _ahead(self, inst: Instrument) -> int:
        """Scheduled bars a forecast needs after its origin: the longest horizon, and a trading day for B3."""
        return max(max(h.bars(inst) for h in self.config.horizons), inst.bars_per_day)

    def walk_forward(self, panels: Mapping[str, pd.DataFrame], start: pd.Timestamp, end: pd.Timestamp | None = None,
                     next_bars: NextBars | None = None, calendar: MarketCalendar | None = None) -> WalkForward:
        """Refit on the grid and forecast only out of sample: every origin in [start, end] uses the state of the latest
        anchor at or before it. ``next_bars`` defaults to the config's; ``NextBars.PANEL`` is the study's convention
        (the calendar's closures apply to ``NextBars.SCHEDULE`` only). A symbol without a panel, with an empty one or
        with no forecast in the run is named in ``forecasts.failed``; ``PanelError`` when no symbol has a forecast. The
        ridge monitor's pauses do not apply (they are the live calls'), and the books' σ*² is measured at the run's
        first refit."""
        return self._walk(panels, start, end, next_bars, calendar, {})

    def _walk(self, panels: Mapping[str, pd.DataFrame], start: pd.Timestamp, end: pd.Timestamp | None,
              next_bars: NextBars | None, calendar: MarketCalendar | None,
              carried: Mapping[str, BookTargets]) -> WalkForward:
        """``walk_forward`` whose refits keep ``carried``'s σ*² (by symbol) when neither of the two states before them
        holds one (the monitor's replay: the held states' σ*²)."""
        mode = self.config.next_bars if next_bars is None else next_bars
        calendar = calendar or NO_CALENDAR
        start = self._utc(start)
        end = None if end is None else self._utc(end)
        failed: dict[str, VolError] = {}
        for s in self.config.symbols:
            problem = _panel_problem(panels.get(s), bool(self.config.ridge_kinds(s)))
            if problem is not None:
                failed[s] = PanelError(f"{s}: {problem}")
        usable = [s for s in self.config.symbols if s not in failed]
        if not usable:
            raise PanelError(f"no usable panel: {'; '.join(str(e) for e in failed.values())}")
        last = max(panels[s].index[-1] for s in usable)
        end = last if end is None else min(end, last)
        marks = anchors(start, end, self.config.refit_days, self.config.anchor_origin)
        windows = list(zip(marks[:-1], marks[1:]))
        record = self.config.fallback is Fallback.AUTO
        states: list[VolState] = []
        for a, _ in windows:
            before = (states[-1] if states else None, states[-2] if len(states) > 1 else None)
            states.append(self._fit_at(panels, a, calendar, before[:1], record,
                                       dict(carried) | _carried_targets(*before)))
        seed_state = None                                    # the anchor before the first window, fitted on demand
        caches = []
        for a, b in windows:
            firsts = [panels[s].index[max(int(panels[s].index.searchsorted(a)) - 1, 0)] for s in usable]
            caches.append(_CrossCache(panels, min(firsts) - CROSS_SPAN, b))
        frames, errors = [], {}
        for s in usable:
            try:
                frame, seed_state = self._walk_symbol(s, panels, calendar, mode, start, end, marks, states, caches,
                                                      seed_state, record)
            except VolError as exc:
                failed[s] = errors[s] = exc
                continue
            if frame is not None:
                frames.append(frame)
            else:
                reasons = sorted({st.skipped[s] for st in states if s in st.skipped})
                failed[s] = PanelError(f"{s}: no forecast in [{start}, {end}]: {'; '.join(reasons) or 'no bars'}")
        book_parts = self._walk_books(panels, calendar, mode, start, end, marks, states, usable, failed)
        if not frames:
            if errors:
                first = next(iter(errors.values()))
                first.add_note("every symbol failed: " + "; ".join(f"{s}: {e}" for s, e in failed.items()))
                raise first
            raise PanelError(f"no symbol has {MIN_TRAIN_WEEKS} weeks of training bars before an anchor in "
                             f"[{start}, {end}]")
        return WalkForward(VolForecast(_frame(frames), failed), tuple(states), *book_parts)

    def _walk_books(self, panels: Mapping[str, pd.DataFrame], calendar: MarketCalendar, mode: NextBars,
                    start: pd.Timestamp, end: pd.Timestamp, marks: pd.DatetimeIndex, states: list[VolState],
                    usable: list[str], failed: dict[str, VolError]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Every booked symbol's book; a symbol whose book fails is named in ``failed`` (as ``"<symbol> book"``)."""
        cfg = self.config
        booked = [s for s in cfg.book if s in usable]
        if not booked:
            return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
        gaps = {s: with_gap(panels[s]) for s in dict.fromkeys(booked + list(cfg.basket))
                if _panel_problem(panels.get(s), False) is None}
        caches = []
        for a, b in zip(marks[:-1], marks[1:]):
            firsts = [gaps[s].index[max(int(gaps[s].index.searchsorted(a)) - 1, 0)] for s in booked]
            caches.append(_CrossCache(gaps, min(firsts) - CROSS_SPAN, b, gap=True))
        out = ([], [], [])
        for s in booked:
            try:
                parts = self._walk_book(s, panels, gaps[s], calendar, mode, start, end, marks, states, caches)
            except VolError as exc:
                failed[f"{s} book"] = exc
                continue
            if parts is None:
                failed[f"{s} book"] = PanelError(f"{s}: no span model or target in [{start}, {end}]")
                continue
            for bucket, part in zip(out, parts):
                bucket.append(part)
        return tuple(pd.concat(b, ignore_index=True) if b else pd.DataFrame() for b in out)

    def _walk_symbol(self, s: str, panels: Mapping[str, pd.DataFrame], calendar: MarketCalendar, mode: NextBars,
                     start: pd.Timestamp, end: pd.Timestamp, marks: pd.DatetimeIndex, states: list[VolState],
                     caches: list[_CrossCache], seed_state: VolState | None,
                     record: bool) -> tuple[dict[str, np.ndarray] | None, VolState | None]:
        """One symbol's walk-forward frame (None without a forecast) and the seed state, fitted on demand."""
        windows = list(zip(marks[:-1], marks[1:]))
        panel, inst = panels[s], self.config.instruments[s]
        idx = panel.index
        grid, rv_grid = None, None
        if mode is NextBars.SCHEDULE:
            first = int(idx.searchsorted(max(marks[0], start)))
            grid = ScheduleGrid(inst, idx[max(first - 1, 0)], end, calendar.closures.get(s), self._ahead(inst))
            rv_grid = grid_rv(panel, grid)                               # aligned once for every window
        blocks, lead = [], 0
        for k, (state, (a, b)) in enumerate(zip(states, windows)):
            p0 = max(int(idx.searchsorted(a)), int(idx.searchsorted(start)))
            p1 = min(int(idx.searchsorted(b)), int(idx.searchsorted(end, side="right")))
            if s not in state.fits or p0 >= p1:
                continue
            if not blocks and p0 > 0:                    # the bar before the first origin: its 1-step forecast,
                before = idx[p0 - 1]                     # from the state live for it, as live holds it
                if before >= a:
                    p0, lead = p0 - 1, 1
                else:
                    prior_anchor = previous_anchor(a, self.config.refit_days)                   # same grid
                    if k == 0 and seed_state is None and before >= prior_anchor:
                        seed_state = self._fit_at(panels, prior_anchor, calendar, (), record)
                    prior = seed_state if k == 0 else states[k - 1]
                    if prior is not None and before >= prior.anchor and s in prior.fits:
                        blocks.append(self._block_for(s, prior, panels, calendar, p0 - 1, p0, mode, grid, True,
                                                      caches[k], rv_grid))
                        lead = 1
            blocks.append(self._block_for(s, state, panels, calendar, p0, p1, mode, grid, True, caches[k], rv_grid))
        return (_assemble(s, blocks, self.config.horizons, lead, True) if blocks else None), seed_state

    # -- books ----------------------------------------------------------------------------------------------------
    def _span_block(self, s: str, state: VolState, panels: Mapping[str, pd.DataFrame], gap: pd.DataFrame,
                    calendar: MarketCalendar, p0: int, p1: int, mode: NextBars, grid: ScheduleGrid | None,
                    cross: _CrossCache, live: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The book's span forecast (σ̂² over the next trading day or week) for rows [p0, p1) of the gap panel, the span
        model used at each and why not the configured one. V3's ridge falls back to F1's span model per origin like the
        forecasts do; ``live``: the ridge monitor's pause applies."""
        cfg = self.config
        book, inst = cfg.book[s], cfg.instruments[s]
        fit = state.span.get(s)
        if fit is None:
            raise PanelError(f"{s}: the state anchored at {state.anchor} holds no span model "
                             f"({state.book_skipped.get(s, 'not fitted')})")
        c, day, week = book.cadence, inst.bars_per_day, inst.bars_per_week
        lo = max(0, p0 - week - 1)
        hi = min(len(gap), p1 + (2 * week if c is Cadence.WEEKLY else day) + 1)
        work = gap.iloc[lo:hi]
        sx = fit.profile.expected(work)
        idx = work.index.as_unit("ns")
        rows = np.arange(p0 - lo, p1 - lo)
        bars = idx[rows]
        x_all = har_features(work["rv"].to_numpy(dtype=np.float64) / sx, inst, fit.floor_star)
        x1 = x_all[rows]
        if mode is NextBars.PANEL:
            big = span_sum(sx, work.index, inst, c)[rows]
        else:
            g0 = int(grid.grid.searchsorted(bars[0], side="right"))
            g1 = min(len(grid.grid), int(grid.grid.searchsorted(bars[-1] + WEEK, side="right")) + day + 1)
            s_grid = np.full(len(grid.grid), np.nan)
            s_grid[g0:g1] = fit.profile.expected({k: v[g0:g1] for k, v in grid.clock.items()})
            big = grid.sum_next(s_grid, bars, day) if c is Cadence.DAILY else grid.sum_within(s_grid, bars, WEEK)
        hf = fit.har[c]
        har = big * np.exp(predict_linear(hf.beta, x1)) * hf.smear
        n = len(rows)
        model = np.full(n, str(SpanForecaster.HAR_SEASONAL), dtype=object)
        if book.forecaster is not SpanForecaster.RIDGE_POOLED:
            return har, model, np.full(n, "", dtype=object)
        try:
            if live:
                self._check_not_paused(s)
            holidays, releases = calendar.for_ridge()
            ridge_model = state.span_ridge.get(c)
            if ridge_model is None or s not in ridge_model.smear:
                why = state.ridge_skipped.get(f"span ridge {c}", "not in the pooled span fit")
                raise PanelError(f"{s}: the state anchored at {state.anchor} holds no span ridge for it ({why})")
            absent = sorted(b for b in state.span_basket if b != s and _panel_problem(panels.get(b), True))
            if absent:
                raise PoolError(f"{s}: the cross-asset input needs the basket panels {absent}")
        except (CalendarCoverageError, PoolError, PanelError, _Paused) as exc:
            if cfg.fallback is Fallback.RAISE and not isinstance(exc, _Paused):
                raise
            why = "paused" if isinstance(exc, _Paused) else "unavailable"
            return har, model, np.full(n, f"ridge_pooled {why}, F1 used: {exc}", dtype=object)
        ahead = _next_opens(idx, rows, bars, mode, grid, day)
        week_end = (bars + WEEK).asi8 + HOUR.value if c is Cadence.WEEKLY else None
        covered, why = _covered(bars, ahead, releases, holidays, week_end)
        if cfg.fallback is Fallback.RAISE and not covered.all():
            raise CalendarCoverageError(f"{s}: {why[~covered][0]}")
        nxt = np.full((len(idx), day), NO_BAR, dtype=np.int64)
        nxt[rows[covered]] = ahead[covered]
        now, day_mean = cross.factor(state, s, day).at(idx)
        x3 = b3_matrix(work, sx, fit.floor_star, inst, nxt, holidays, releases, now, day_mean, x_all)[rows]
        if c is Cadence.WEEKLY:
            x3 = np.c_[x3, week_events(bars, releases)]
        x3 = np.c_[x3, class_dummies(inst, n)]
        ridge = big * np.exp(ridge_model.predict(x3)[:, 0]) * ridge_model.smear[s][0]
        return (np.where(covered, ridge, har), np.where(covered, str(SpanForecaster.RIDGE_POOLED), model),
                np.where(covered, "", "ridge_pooled unavailable, F1 used: " + why))

    def _walk_book(self, s: str, panels: Mapping[str, pd.DataFrame], gap: pd.DataFrame, calendar: MarketCalendar,
                   mode: NextBars, start: pd.Timestamp, end: pd.Timestamp, marks: pd.DatetimeIndex,
                   states: list[VolState], caches: list[_CrossCache]) -> tuple[pd.DataFrame, ...] | None:
        """One symbol's book over [start, end]: span forecasts and σ*² from each window's state, then the decisions or
        checks, the simulated path and the weekly yardstick."""
        cfg = self.config
        book, inst = cfg.book[s], cfg.instruments[s]
        idx = gap.index
        grid = None
        if mode is NextBars.SCHEDULE:
            first = int(idx.searchsorted(max(marks[0], start)))
            grid = ScheduleGrid(inst, idx[max(first - 1, 0)], end, calendar.closures.get(s), self._ahead(inst))
        parts = []
        for k, (state, (a, b)) in enumerate(zip(states, zip(marks[:-1], marks[1:]))):
            p0 = max(int(idx.searchsorted(a)), int(idx.searchsorted(start)))
            p1 = min(int(idx.searchsorted(b)), int(idx.searchsorted(end, side="right")))
            if p0 >= p1 or s not in state.span or s not in state.targets:
                continue
            f, m, r = self._span_block(s, state, panels, gap, calendar, p0, p1, mode, grid, caches[k])
            t = state.targets[s].variance
            parts.append(pd.DataFrame({"forecast": f, "model": m, "reason": r, "tv": t[book.cadence],
                                       "tw": t[Cadence.WEEKLY]}, index=idx[p0:p1]))
        if not parts:
            return None
        fc = pd.concat(parts)
        lo, hi = int(idx.searchsorted(start)), int(idx.searchsorted(end, side="right"))
        if book.kind is BookKind.DAILY:
            rows = decision_rows(idx, inst, book.cadence, start)
            rows = rows[rows < hi]
        else:
            rows = np.arange(lo, hi)
            skip = book.skip_hours(inst)
            if skip:
                rows = rows[~np.isin(self._next_hour_ny(idx, rows, mode, grid), skip)]
        sel = fc.reindex(idx[rows])
        vals = sel["forecast"].to_numpy(dtype=np.float64)
        ok = np.isfinite(vals) & (vals > 0)
        if len(rows) and not ok.any():
            raise PanelError(f"{s}: no {book.cadence} span forecast is finite at any of the {len(rows)} decisions in "
                             f"[{start}, {end}]")
        rows, sel = rows[ok], sel[ok]
        tv = sel["tv"].to_numpy(dtype=np.float64)
        target = weights(vals[ok], tv, book.cap)
        held = band_path(target, book.band) if book.kind is BookKind.BAND else target
        path = simulate(gap, rows, held, cost_rate(gap, inst, book.spread))
        week_rows = decision_rows(idx, inst, Cadence.WEEKLY, start)
        week_rows = week_rows[week_rows < hi]
        tw = fc["tw"].reindex(idx).ffill().to_numpy(dtype=np.float64)[week_rows]   # the state live at the week's start
        wk = weekly(path, week_rows, tw)
        traded = np.r_[True, np.diff(held) != 0.0] if book.kind is BookKind.BAND else np.ones(len(held), dtype=bool)
        decisions = pd.DataFrame({"symbol": s, "bar": idx[rows], "target_w": target, "held_w": held, "trade": traded,
                                  "forecast": vals[ok], "target_var": tv, "model": sel["model"].to_numpy(),
                                  "reason": sel["reason"].to_numpy()})
        first_row = rows[0] if len(rows) else lo
        bars = path.iloc[first_row:hi].rename_axis("bar").reset_index().assign(symbol=s)
        return (bars[["symbol", "bar", "w", "pnl", "var", "cost", "dw"]],
                wk.rename_axis("week").reset_index().assign(symbol=s), decisions)

    @staticmethod
    def _next_hour_ny(idx: pd.DatetimeIndex, rows: np.ndarray, mode: NextBars, grid: ScheduleGrid | None) -> np.ndarray:
        """New York hour of the bar after each row: the next scheduled bar, or the next kept row (-1 when none)."""
        if mode is NextBars.PANEL:
            return idx[np.minimum(rows + 1, len(idx) - 1)].tz_convert(NEW_YORK).hour.to_numpy()
        nxt = grid.next_bar(idx[rows])
        out = np.full(len(rows), -1)
        ok = nxt != NO_BAR
        out[ok] = HOUR_CLOCK.fields(nxt[ok]).ny_hour
        return out

    def target(self, panels: Mapping[str, pd.DataFrame], held: Mapping[str, float] | None = None,
               at: pd.Timestamp | None = None, calendar: MarketCalendar | None = None) -> BookDecision:
        """The book's decision for every booked symbol at the latest bar closed by ``at`` (default: the system clock):
        V1 sizes at its decision bars (the 09:00 New York bar; weekly, the first of the week) and holds otherwise; a
        band book trades when the target leaves the band around ``held`` (a flat or missing position builds at the
        target), never into the reopen hours where they are skipped. A symbol that cannot decide leaves the result and
        its error goes in ``failed`` (the errors of ``forecast``); when none can, the first symbol's error is raised."""
        if self.state is None:
            raise VolError("fit or load a state first")
        cfg = self.config
        if not cfg.book:
            raise VolError("no books are configured (VolConfig(book=...))")
        at = self._utc(at)
        calendar = calendar or NO_CALENDAR
        held = held or {}
        gaps = {s: with_gap(self._tail(s, panels[s], at)) for s in dict.fromkeys(list(cfg.book) + list(cfg.basket))
                if _panel_problem(panels.get(s), s in cfg.book and cfg.book[s].forecaster is
                                  SpanForecaster.RIDGE_POOLED) is None}
        firsts = [panels[s].index[max(p - 2, 0)] for s in cfg.book if s in panels and len(panels[s])
                  and (p := int(panels[s].index.searchsorted(at - HOUR, side="right"))) > 0]
        cross = _CrossCache(gaps, min(firsts, default=at) - CROSS_SPAN, at, gap=True)
        rows, failed = [], {}
        for s in cfg.book:
            try:
                rows.append(self._target_symbol(s, panels, gaps, calendar, at, held.get(s), cross))
            except VolError as exc:
                failed[s] = exc
        if not rows:
            first = next(iter(failed.values()))
            if len(failed) > 1:
                first.add_note("every booked symbol failed: " + "; ".join(f"{s}: {e}" for s, e in failed.items()))
            raise first
        return BookDecision(pd.DataFrame(rows, columns=BOOK_COLUMNS), failed)

    def _tail(self, s: str, panel: pd.DataFrame, at: pd.Timestamp) -> pd.DataFrame:
        """The rows a decision at ``at`` reads: two weeks of the symbol's rows before its latest bar (the span inputs
        and the week's decision bars) and the basket's day before it (the cross-asset factor), plus one row whose close
        starts the weekend gap."""
        idx = panel.index
        week = self.config.instruments[s].bars_per_week if s in self.config.instruments else 0
        by_rows = int(idx.searchsorted(at - HOUR, side="right")) - 2 * week - 3
        by_time = int(idx.searchsorted(at - CROSS_SPAN - WEEK)) - 1
        return panel.iloc[max(min(by_rows, by_time), 0):]

    def _target_symbol(self, s: str, panels: Mapping[str, pd.DataFrame], gaps: Mapping[str, pd.DataFrame],
                       calendar: MarketCalendar, at: pd.Timestamp, held: float | None, cross: _CrossCache) -> dict:
        cfg = self.config
        book, inst = cfg.book[s], cfg.instruments[s]
        problem = _panel_problem(panels.get(s), book.forecaster is SpanForecaster.RIDGE_POOLED)
        if problem is not None:
            raise PanelError(f"{s}: {problem}")
        gap = gaps[s]
        idx = gap.index
        p = int(idx.searchsorted(at - HOUR, side="right"))
        if p == 0:
            raise PanelError(f"{s}: no bar closed by {at}")
        bar = idx[p - 1]
        state = self._active(bar)
        if state is None:
            raise StateMismatchError(f"{s}: no held state was live for the bar at {bar}")
        if at - state.anchor > cfg.max_state_age:
            raise StaleStateError(f"the state anchored at {state.anchor} is {at - state.anchor} old at {at} (limit "
                                  f"{cfg.max_state_age.days} days)")
        grid = ScheduleGrid(inst, idx[max(p - 2, 0)], max(bar, at), calendar.closures.get(s), self._ahead(inst))
        missed = int(grid.grid.searchsorted(at - HOUR, side="right") - grid.grid.searchsorted(bar, side="right"))
        if missed > cfg.max_missing_hours:
            raise StaleDataError(f"{s}: the latest closed bar opened at {bar}; {missed} scheduled hours have closed "
                                 f"since, by {at} (limit {cfg.max_missing_hours}): the feed has stopped")
        f, m, r = self._span_block(s, state, panels, gap, calendar, p - 1, p, NextBars.SCHEDULE, grid, cross, live=True)
        if not np.isfinite(f[0]) or f[0] <= 0:
            raise PanelError(f"{s}: the span forecast for the bar at {bar} is not finite (too little history)")
        if s not in state.targets:
            raise PanelError(f"{s}: the state anchored at {state.anchor} holds no book target")
        tv = state.targets[s].variance[book.cadence]
        target = float(weights(f[:1], tv, book.cap)[0])
        h = 0.0 if held is None or not np.isfinite(held) else float(held)
        reason = r[0]
        if book.kind is BookKind.DAILY:
            ny = bar.tz_convert(NEW_YORK)
            since = ny.normalize() - pd.Timedelta(days=ny.dayofweek) if book.cadence is Cadence.WEEKLY else bar
            rows = decision_rows(idx[:p], inst, Cadence.DAILY, since)        # weekly: the week's first decision bar
            trade = bool(len(rows)) and rows[0] == p - 1
            if not trade:
                reason = reason or "not a decision bar"
        elif self._next_hour_ny(idx, np.array([p - 1]), NextBars.SCHEDULE, grid)[0] in book.skip_hours(inst):
            trade, reason = False, reason or "the next bar opens in the reopen hours"
        else:
            trade = h <= 0 or abs(np.log(target / h)) > book.band
        return {"symbol": s, "bar": bar, "target_w": target if trade else h, "held_w": h, "trade": trade,
                "forecast": float(f[0]), "target_var": tv, "model": m[0], "reason": reason}

    # -- monitors -------------------------------------------------------------------------------------------------
    def _pause_reason(self, s: str) -> str | None:
        if s not in self.paused:
            return None
        return (f"the ridge monitor tripped while the state anchored at {self.paused[s]} was live; F1 until it clears "
                f"after a later refit")

    def _check_not_paused(self, s: str) -> None:
        if (why := self._pause_reason(s)) is not None:
            raise _Paused(why)

    def monitor(self, panels: Mapping[str, pd.DataFrame], at: pd.Timestamp | None = None,
                calendar: MarketCalendar | None = None, log: ForecastLog | None = None) -> MonitorReport:
        """The three monitors at ``at`` (default: the system clock), from the forecasts and decisions in ``log`` over
        the last 13 weeks, or, without a log, from a replay of those weeks (refitted, the book sized with the held
        states' σ*²). A tripped ridge monitor pauses the symbol's ridge (``Fallback.AUTO``; ``Fallback.RAISE`` only
        flags) until a state newer than the one live when it tripped scores at or under the threshold; ``apply`` puts
        the report's pauses into the engine. A monitor without enough scored history (the ridge's forecasts spanning
        under 12 of the 13 weeks, fewer than 4 weeks of book) reports ``Action.WAIT`` and leaves a pause as it is.
        Raises ``StaleStateError`` past two refit periods."""
        if self.state is None:
            raise VolError("fit or load a state first")
        cfg = self.config
        at = self._utc(at)
        calendar = calendar or NO_CALENDAR
        age = at - self.state.anchor
        if age > cfg.max_state_age:
            raise StaleStateError(f"the last refit (anchor {self.state.anchor}) is {age} old (limit "
                                  f"{cfg.max_state_age.days} days)")
        start = at - RIDGE_WINDOW
        if log is None:
            replay = self._walk(panels, start, at, None, calendar, _carried_targets(self.state, self.previous))
            forecasts, weekly_frames = replay.forecasts.frame, replay.weekly
        else:
            forecasts = log.forecasts(start, at)
            weekly_frames = self._logged_weekly(panels, log.decisions(start, at), start, at)
        rows, paused = [], dict(self.paused)
        for s in cfg.symbols:
            inst = cfg.instruments[s]
            rows.append({"symbol": s, "monitor": str(Monitor.FRESHNESS), "value": age / pd.Timedelta(days=1),
                         "low": np.nan, "high": REFIT_FLAG_AGE / pd.Timedelta(days=1),
                         "action": str(Action.FLAG if age > REFIT_FLAG_AGE else Action.OK)})
            if cfg.forecaster[s].get(Horizon.H1) in RIDGE_KINDS:
                ratio, span = np.nan, pd.Timedelta(0)
                if not forecasts.empty:
                    h1 = forecasts[(forecasts["symbol"] == s) & (forecasts["horizon"] == str(Horizon.H1))]
                    h1 = h1.assign(realised=h1["realised"] if "realised" in h1 else _next_rv(panels.get(s), h1))
                    ratio, span = ridge_ratio(h1), scored_span(h1)
                limit = RIDGE_QLIKE_RATIO[inst.asset_class]
                if not np.isfinite(ratio) or span < RIDGE_MIN_SPAN:
                    action = Action.WAIT
                elif ratio > limit:
                    action = Action.FALL_BACK if cfg.fallback is Fallback.AUTO else Action.FLAG
                    if action is Action.FALL_BACK:
                        paused.setdefault(s, self.state.anchor)
                elif s in paused and self.state.anchor > paused[s]:                 # cleared on a later state's evidence
                    paused.pop(s)
                    action = Action.CLEARED
                else:
                    action = Action.OK
                rows.append({"symbol": s, "monitor": str(Monitor.RIDGE), "value": ratio, "low": np.nan, "high": limit,
                             "action": str(action)})
            if s in cfg.book:
                mine = (weekly_frames[weekly_frames["symbol"] == s] if "symbol" in weekly_frames
                        else pd.DataFrame({"q": []}))
                q, (low, high) = book_q(mine), BOOK_Q_BAND[inst.asset_class]
                action = Action.WAIT if not np.isfinite(q) else Action.OK if low <= q <= high else Action.FLAG
                rows.append({"symbol": s, "monitor": str(Monitor.BOOK), "value": q, "low": low, "high": high,
                             "action": str(action)})
        return MonitorReport(pd.DataFrame(rows, columns=FLAG_COLUMNS), paused)

    def apply(self, report: MonitorReport) -> "VolEngine":
        """This engine with the report's ridge pauses (``save`` keeps them next to the state)."""
        engine = VolEngine(self.config, self.state, self.previous)
        engine._unsaved, engine.paused = self._unsaved, report.paused
        return engine

    def _logged_weekly(self, panels: Mapping[str, pd.DataFrame], decisions: pd.DataFrame, start: pd.Timestamp,
                       at: pd.Timestamp) -> pd.DataFrame:
        """The weekly yardstick of the logged book decisions: the weights they set, simulated on the gap panels."""
        cfg = self.config
        out = []
        for s, book in cfg.book.items():
            if decisions.empty or s not in panels or self.state is None or s not in self.state.targets:
                continue
            mine = decisions[decisions["symbol"] == s]
            if mine.empty:
                continue
            gap, inst = with_gap(panels[s]), cfg.instruments[s]
            rows = gap.index.get_indexer(pd.DatetimeIndex(mine["bar"]))
            keep = rows >= 0
            path = simulate(gap, rows[keep], mine["target_w"].to_numpy(dtype=np.float64)[keep],
                            cost_rate(gap, inst, book.spread))
            week_rows = decision_rows(gap.index, inst, Cadence.WEEKLY, start)
            week_rows = week_rows[gap.index[week_rows] <= at]
            out.append(weekly(path, week_rows, self.state.targets[s].variance[Cadence.WEEKLY]).assign(symbol=s))
        return pd.concat(out) if out else pd.DataFrame()

    # -- persistence ----------------------------------------------------------------------------------------------
    def save(self, directory: Path) -> Path:
        """Write the held state, and the previous one when ``fit`` made it and it was never saved (a first start that
        fits the anchor before the due one, a backfill), so a reload holds both. Returns the held state's folder."""
        if self.state is None:
            raise VolError("nothing to save: no state")
        if self.previous is not None and any(self.previous is u for u in self._unsaved):
            self.previous.save(directory)
        path = self.state.save(directory)
        self._unsaved = ()
        _write_paused(Path(directory), self.paused)
        return path

    @classmethod
    def load(cls, config: VolConfig, directory: Path) -> "VolEngine":
        """The engine with the latest complete snapshot under ``directory`` and, when it was fitted under the same
        config, the one before it. Raises ``StateMismatchError`` when the latest does not belong to ``config``. A
        version a concurrent save removed between listing and reading is listed again."""
        for attempt in range(LOAD_ATTEMPTS):
            paths = saved_states(directory)
            if not paths:
                raise VolError(f"no saved state under {directory}")
            try:
                state = VolState.load(paths[-1])
                previous = VolState.load(paths[-2]) if len(paths) > 1 else None
                break
            except (FileNotFoundError, PermissionError):      # a concurrent save superseded the version picked
                if attempt == LOAD_ATTEMPTS - 1:
                    raise
        if previous is not None and previous.config_hash != state.config_hash:
            previous = None
        engine = cls(config, state, previous)
        engine.paused = _read_paused(Path(directory))
        return engine


class _Paused(VolError):
    """The ridge monitor paused the symbol's ridge (an F1 fallback in either fallback mode)."""


PAUSED_FILE = "monitor.json"


def _carried_targets(*states: VolState | None) -> dict[str, BookTargets]:
    """The book targets σ*² by symbol from the first of ``states`` that holds each (pass the later state first)."""
    out: dict[str, BookTargets] = {}
    for st in states:
        if st is not None:
            for s, t in st.targets.items():
                out.setdefault(s, t)
    return out


def _write_paused(directory: Path, paused: Mapping[str, pd.Timestamp]) -> None:
    """The ridge pauses next to the state (written only when there is one to keep or an earlier one to clear)."""
    if not paused and not (directory / PAUSED_FILE).exists():
        return
    tmp = directory / f".{PAUSED_FILE}.tmp"
    tmp.write_text(json.dumps({s: a.isoformat() for s, a in paused.items()}), encoding="utf-8")
    os.replace(tmp, directory / PAUSED_FILE)


def _read_paused(directory: Path) -> Mapping[str, pd.Timestamp]:
    path = directory / PAUSED_FILE
    if not path.exists():
        return MappingProxyType({})
    return MappingProxyType({s: pd.Timestamp(a) for s, a in json.loads(path.read_text(encoding="utf-8")).items()})


def _next_rv(panel: pd.DataFrame | None, rows: pd.DataFrame) -> np.ndarray:
    """The realised RV of each row's next bar (NaN where it is not in the panel yet)."""
    if panel is None or rows.empty:
        return np.full(len(rows), np.nan)
    rv = pd.Series(panel["rv"].to_numpy(dtype=np.float64), index=panel.index)
    return rv.reindex(pd.DatetimeIndex(rows["next_bar"])).to_numpy()


def _emitted_h1(emitted: VolForecast, symbol: str, bar: pd.Timestamp) -> tuple[float, int] | None:
    """(variance, next bar in UTC ns) of the 1-step forecast ``emitted`` issued for ``symbol`` at ``bar``."""
    f = emitted.frame
    row = f[(f["symbol"] == symbol) & (f["horizon"] == str(Horizon.H1)) & (f["bar"] == bar)]
    if row.empty:
        return None
    nxt = row["next_bar"].iloc[0]
    return float(row["variance"].iloc[0]), NO_BAR if pd.isna(nxt) else pd.Timestamp(nxt).as_unit("ns").value


def _check_attachable(config: VolConfig, state: VolState) -> None:
    digest = config.digest()
    if state.config_hash != digest:
        raise StateMismatchError(f"the state anchored at {state.anchor} was fitted under config {state.config_hash}, "
                                 f"this config is {digest} (symbols, horizons, forecasters, instruments, window)")
    for s, f in state.fits.items():
        if config.instruments.get(s) != f.instrument:
            raise StateMismatchError(f"{s}: the state was fitted for {f.instrument}, the config has "
                                     f"{config.instruments.get(s)}")
