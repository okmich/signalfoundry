"""``VolConfig`` and ``VolEngine``: one engine and one code path for research and live.

``fit`` learns a frozen ``VolState`` at a refit anchor; ``forecast`` reads it; ``walk_forward`` is the same calls in a
loop over the refit grid and the only research entry point. This build stage carries the forecasters: F1 (HAR
seasonal), F2 (ridge on B3, pooled over the pool symbols) and F3 (ridge on B3, own symbol); the books arrive with a
later build step of the promotion spec.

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
"""
from __future__ import annotations

import enum
import hashlib
import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType

import numpy as np
import pandas as pd

from okmich_quant_core.market_session import to_utc
from okmich_quant_ml.volatility.calendar import NO_CALENDAR, HolidayDates, MarketCalendar, ReleaseCalendar
from okmich_quant_ml.volatility.errors import (CalendarCoverageError, PanelError, PoolError, StaleDataError,
                                               StaleStateError, StateMismatchError, VolError)
from okmich_quant_ml.volatility.forecasters import (MIN_TRAIN_WEEKS, RIDGE_HORIZONS, Horizon, RidgeModel, SymbolFit,
                                                    calibration, deseasonalised, fit_ridge, fit_symbol, forward_sum,
                                                    predict_linear, with_smear)
from okmich_quant_ml.volatility.inputs import (B3_COLUMNS, B3_INPUTS, CLASS_COLUMNS, CROSS_SPAN, NO_BAR, CrossFactor,
                                               b3_matrix, basket_star, class_dummies, cross_factor_series, next_rows,
                                               ridge_rows)
from okmich_quant_ml.volatility.instruments import FXPIG_BASKET, FXPIG_INSTRUMENTS, FXPIG_POOL, Instrument
from okmich_quant_ml.volatility.profile import SeasonalProfile
from okmich_quant_ml.volatility.schedule import (ANCHOR_ORIGIN, HOUR, REFIT_DAYS, TRAIN_MONTHS, NextBars, ScheduleGrid,
                                                 anchors, due_anchor, grid_anchor, grid_index, previous_anchor,
                                                 train_start)
from okmich_quant_ml.volatility.state import POOLED, VolState, saved_states

RETUNE_EVERY = 3
LOAD_ATTEMPTS = 3                                 # a load re-lists the snapshots when a concurrent save removed one
STAR_HISTORY = pd.Timedelta(days=14)              # basket history read before a refit's training window
FORECAST_COLUMNS = ["symbol", "bar", "horizon", "variance", "vol", "expected", "rv_star", "surprise", "model", "reason",
                    "available_at", "next_bar"]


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
        chosen = {s: {h: ForecasterKind(k) for h, k in self.forecaster.get(s, {}).items()} for s in self.symbols}
        for s, by_h in chosen.items():
            for h in self.horizons:
                by_h.setdefault(h, ForecasterKind.HAR_SEASONAL)
            extra = sorted(str(h) for h in by_h if h not in self.horizons)
            if extra:
                raise ValueError(f"{s}: forecasters set for {extra}, which are not among the horizons")
            if ForecasterKind.RIDGE_POOLED in by_h.values() and s not in self.pool:
                raise ValueError(f"{s}: the pooled ridge (F2) needs the symbol in the pool")
        object.__setattr__(self, "forecaster", MappingProxyType({s: MappingProxyType(v) for s, v in chosen.items()}))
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
        return any(self.ridge_kinds(s) for s in self.symbols)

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
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]


@dataclass(frozen=True)
class VolForecast:
    """One row per symbol × bar × horizon (spec §4.5); ``walk_forward`` adds ``realised`` (V_{t,h}). ``model`` is the
    forecaster that produced the row and ``reason`` why it is not the configured one (empty otherwise). ``failed`` maps
    each configured symbol without rows to the error that stopped it (``StaleDataError`` for a stopped feed,
    ``PanelError`` for no panel, no closed bar or no fit, ...)."""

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


@dataclass(frozen=True)
class WalkForward:
    forecasts: VolForecast
    states: tuple[VolState, ...]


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
           rv_grid: np.ndarray | None = None) -> _Block:
    """Forecasts for ``symbol`` (the config's key) on panel rows [p0, p1); the inputs read the week of rows before p0.
    F1 for every horizon, replaced by ridge on the horizons ``ridge`` names at each origin the release calendar covers.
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
                       day_mean)[rows]
        predicted = {}
        for hz, kind in ridge.kinds.items():
            if kind not in predicted:
                m = ridge.state.own[symbol] if kind is ForecasterKind.RIDGE_OWN else ridge.state.pooled
                xx = b3 if kind is ForecasterKind.RIDGE_OWN else np.c_[b3, class_dummies(inst, len(b3))]
                predicted[kind] = (m.predict(xx), m.smear[symbol])
            pred, smear = predicted[kind]
            j = RIDGE_HORIZONS.index(hz)
            variance[hz] = np.where(covered, big[hz] * np.exp(pred[:, j]) * smear[j], variance[hz])
            model[hz] = np.where(covered, str(kind), model[hz])
            reasons[hz] = np.where(covered, reasons[hz], f"{kind} unavailable, F1 used: " + why)
    return _Block(np.arange(p0, p1), bars, variance, realised, s[rows], rv_star[rows], rv[rows], target, model, reasons)


def grid_rv(panel: pd.DataFrame, grid: ScheduleGrid) -> np.ndarray:
    """The panel's RV on the schedule grid (NaN where a scheduled bar is missing from the panel)."""
    rv = pd.Series(panel["rv"].to_numpy(dtype=np.float64), index=panel.index.as_unit("ns"))
    return rv.reindex(grid.grid).to_numpy()


PANEL_COLUMNS = ("rv", "dst", "ny_hour", "weekday", "week_open", "day")      # what F1 and the profile read


def _panel_problem(panel: pd.DataFrame | None, ridge: bool) -> str | None:
    """Why ``panel`` cannot be used (missing, empty, without the columns F1 or B3 read, or an index that is not
    timezone-aware, sorted and unique), or None."""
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
    return None


def _covered(bars: pd.DatetimeIndex, ahead: np.ndarray, releases: ReleaseCalendar,
             holidays: HolidayDates) -> tuple[np.ndarray, np.ndarray]:
    """Per origin: whether the calendars cover its inputs (releases up to the end of its next-bars window, every New
    York month in between fetched, holiday dates for those years), and why not."""
    present = np.where(ahead != NO_BAR, ahead, np.iinfo(np.int64).min)
    last = present.max(axis=1)
    until = np.where(last != np.iinfo(np.int64).min, last + HOUR.value, bars.asi8)
    covered, why = releases.covers(bars.asi8, until)
    years = pd.DatetimeIndex(until + pd.Timedelta(days=1).value).tz_localize("UTC").year
    first_years = bars.year
    in_years = (first_years >= holidays.first_year) & (years <= holidays.last_year)
    why = np.where(covered & ~in_years, f"holiday dates cover {holidays.first_year}-{holidays.last_year}", why)
    return covered & in_years, why


def _assemble(symbol: str, blocks: list[_Block], horizons: tuple[Horizon, ...], lead: int, with_realised: bool,
              seed: tuple[float, int] | None = None) -> pd.DataFrame:
    """The long frame of ``blocks`` (ascending, contiguous panel rows) without their first ``lead`` rows, with
    ``surprise`` from the 1-step forecast emitted at the previous row when it was for this bar. ``seed`` is the
    (variance, next bar) of the 1-step forecast emitted at the row before the first block row."""
    pos = np.concatenate([b.positions for b in blocks])
    bars = pd.DatetimeIndex(np.concatenate([b.bars.asi8 for b in blocks])).tz_localize("UTC")
    rv = np.concatenate([b.rv for b in blocks])
    target = np.concatenate([b.target for b in blocks])
    surprise = np.full(len(pos), np.nan)
    if Horizon.H1 in horizons:
        h1 = np.concatenate([b.variance[Horizon.H1] for b in blocks])
        k = np.arange(1, len(pos))
        ok = (pos[k - 1] == pos[k] - 1) & (target[k - 1] == bars.asi8[k])
        surprise[k[ok]] = rv[k[ok]] / h1[k[ok] - 1]
        if seed is not None and seed[1] == bars.asi8[0]:
            surprise[0] = rv[0] / seed[0]
    n, k_h = len(pos) - lead, len(horizons)
    nxt = target[lead:].astype("datetime64[ns]")
    nxt[target[lead:] == NO_BAR] = np.datetime64("NaT")

    def per_horizon(get) -> np.ndarray:
        return np.concatenate([np.concatenate([get(b, hz) for b in blocks])[lead:] for hz in horizons])

    variance = per_horizon(lambda b, hz: b.variance[hz])
    bar = np.tile(bars.asi8[lead:], k_h)
    columns = {"symbol": np.full(n * k_h, symbol, dtype=object),
               "bar": pd.DatetimeIndex(bar).tz_localize("UTC"),
               "horizon": np.repeat(np.array([str(hz) for hz in horizons], dtype=object), n),
               "variance": variance, "vol": np.sqrt(variance),
               "expected": np.tile(np.concatenate([b.expected for b in blocks])[lead:], k_h),
               "rv_star": np.tile(np.concatenate([b.rv_star for b in blocks])[lead:], k_h),
               "surprise": np.tile(surprise[lead:], k_h),
               "model": per_horizon(lambda b, hz: b.model[hz]),
               "reason": per_horizon(lambda b, hz: b.reason[hz]),
               "available_at": pd.DatetimeIndex(bar + HOUR.value).tz_localize("UTC"),
               "next_bar": pd.DatetimeIndex(np.tile(nxt, k_h)).tz_localize("UTC")}
    if with_realised:
        columns["realised"] = per_horizon(lambda b, hz: b.realised[hz])
    return pd.DataFrame(columns)


@dataclass(frozen=True)
class _RidgePart:
    basket_profiles: dict[str, SeasonalProfile]
    own: dict[str, RidgeModel]
    pooled: RidgeModel | None
    skipped: dict[str, str]
    coverage_end: pd.Timestamp


@dataclass(frozen=True)
class _Alphas:
    """α carried from the cycle's tuning: per symbol for F3, per horizon for F2 (a missing entry is tuned)."""

    own: Mapping[str, Mapping[Horizon, float]]
    pooled: Mapping[Horizon, float] | None


class _CrossCache:
    """The basket's RV* per state over one span, and the cross-asset factor variants built from it, shared by every
    symbol of a call (a symbol's factor leaves the symbol out when it is in the basket)."""

    def __init__(self, panels: Mapping[str, pd.DataFrame], start: pd.Timestamp, end: pd.Timestamp):
        self.panels, self.start, self.end = panels, start, end
        self._star: dict[int, dict[str, pd.Series]] = {}
        self._factor: dict[tuple[int, str | None, int], CrossFactor] = {}

    def factor(self, state: VolState, own: str, bars_per_day: int) -> CrossFactor:
        sid = id(state)
        if sid not in self._star:
            self._star[sid] = basket_star(self.panels, state.basket_profiles, self.start, self.end)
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

    def _holding(self, state: VolState, previous: VolState | None, new: VolState) -> "VolEngine":
        """An engine holding ``state`` and ``previous``; ``new`` (just fitted) and every held state not saved yet are
        written by its next ``save``."""
        engine = VolEngine(self.config, state, previous)
        engine._unsaved = tuple(st for st in (previous, state)
                                if st is not None and (st is new or any(st is u for u in self._unsaved)))
        return engine

    # -- refit ----------------------------------------------------------------------------------------------------
    def _fit_at(self, panels: Mapping[str, pd.DataFrame], anchor: pd.Timestamp, calendar: MarketCalendar,
                donors: tuple[VolState | None, ...] = (), record_ridge_errors: bool = False) -> VolState:
        """The state at ``anchor``: a fit for every symbol that supports one, the reason for every other symbol, and
        the ridge models the config uses. ``donors``: held states whose α a non-retune anchor may reuse.
        ``record_ridge_errors``: a calendar or pool error of the ridge refit goes in ``ridge_skipped`` (its forecasts
        then fall back to F1) instead of raising."""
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
                         "ridge_skipped": part.skipped, "coverage_end": part.coverage_end}
            except (CalendarCoverageError, PoolError) as exc:
                if not record_ridge_errors:
                    raise
                why = f"the ridge refit failed: {exc}"
                failed = {s: why for s in cfg.own_symbols} | ({POOLED: why} if cfg.uses_pooled else {})
                ridge = {"ridge_skipped": failed}
        return VolState(anchor, train_start(anchor, cfg.train_months), index, cfg.digest(), fits, skipped=skipped,
                        **ridge)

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
        pooled = None
        cycle = sorted((d for d in donors if d is not None and grid_anchor(first, cfg.refit_days, cfg.anchor_origin)
                        <= d.anchor < anchor), key=lambda d: d.anchor)
        for d in cycle:
            for s, m in d.own.items():
                own.setdefault(s, m.alphas())
            if pooled is None and d.pooled is not None:
                pooled = d.pooled.alphas()
        i = grid_index(cycle[-1].anchor, cfg.refit_days, cfg.anchor_origin) + 1 if cycle else first
        while i < index and not (set(cfg.own_symbols) <= own.keys() and (pooled is not None or not cfg.uses_pooled)):
            part = self._ridge_at(panels, grid_anchor(i, cfg.refit_days, cfg.anchor_origin), calendar, {},
                                  _Alphas(dict(own), pooled))
            for s, m in part.own.items():
                own.setdefault(s, m.alphas())
            if pooled is None and part.pooled is not None:
                pooled = part.pooled.alphas()
            i += 1
        return _Alphas(own, pooled)

    def _ridge_at(self, panels: Mapping[str, pd.DataFrame], anchor: pd.Timestamp, calendar: MarketCalendar,
                  fits: Mapping[str, SymbolFit], alphas: _Alphas | None) -> _RidgePart:
        """The basket profiles, F3 for each configured own-ridge symbol and F2 over the pool, at ``anchor``."""
        cfg = self.config
        holidays, releases = calendar.for_ridge()
        start = train_start(anchor, cfg.train_months)
        releases.check(start, anchor)
        holidays.check(start - STAR_HISTORY, anchor + pd.Timedelta(days=7))
        needed = list(cfg.basket) + (list(cfg.pool) if cfg.uses_pooled else [])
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
        return _RidgePart(profiles, own, pooled, skipped, releases.coverage_end)

    def _fit_some(self, panels: Mapping[str, pd.DataFrame], anchor: pd.Timestamp, calendar: MarketCalendar,
                  donors: tuple[VolState | None, ...]) -> VolState:
        state = self._fit_at(panels, anchor, calendar, donors)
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
        panels and the release calendar must reach 12 months before the cycle's first anchor."""
        as_of = self._utc(as_of)
        calendar = calendar or NO_CALENDAR
        held, prev = self.state, self.previous
        donors = (held, prev)
        if held is None:
            new = self._fit_some(panels, as_of, calendar, donors)
            return self._holding(new, None, new)
        if as_of > held.anchor:
            new = self._fit_some(panels, as_of, calendar, donors)
            return self._holding(new, held, new)
        if as_of == held.anchor:
            new = self._fit_some(panels, as_of, calendar, (prev,))
            return self._holding(new, prev, new)
        if prev is not None and as_of < prev.anchor:
            raise ValueError(f"as_of {as_of} is before both held states ({prev.anchor}, {held.anchor}); start an "
                             f"engine from the states of that time instead")
        new = self._fit_some(panels, as_of, calendar, () if prev is None or as_of == prev.anchor else (prev,))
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
                   cross: _CrossCache, rv_grid: np.ndarray | None = None) -> _Block:
        """``_block`` for ``s`` on rows [p0, p1) from ``state``, with the ridge sources it needs."""
        panel, inst = panels[s], self.config.instruments[s]
        ridge, reason = self._ridge(s, state, panels, calendar, cross)
        return _block(s, panel, inst, state.fits[s], p0, p1, self.config.horizons, mode, grid, with_realised, ridge,
                      reason, rv_grid)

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
        return VolForecast(pd.concat(frames, ignore_index=True), failed)

    def _forecast_symbol(self, s: str, panels: Mapping[str, pd.DataFrame], at: pd.Timestamp, calendar: MarketCalendar,
                         emitted: VolForecast | None, cross: _CrossCache) -> pd.DataFrame:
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
            return self._block_for(s, st, panels, calendar, p0, p1, NextBars.SCHEDULE, grid, False, cross)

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
        bad = frame.loc[~np.isfinite(frame["variance"].to_numpy()), "horizon"].tolist()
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
        with no forecast in the run is named in ``forecasts.failed``; ``PanelError`` when no symbol has a forecast."""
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
        states, donor = [], None
        for a, _ in windows:
            donor = self._fit_at(panels, a, calendar, (donor,), record)
            states.append(donor)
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
        if not frames:
            if errors:
                first = next(iter(errors.values()))
                first.add_note("every symbol failed: " + "; ".join(f"{s}: {e}" for s, e in failed.items()))
                raise first
            raise PanelError(f"no symbol has {MIN_TRAIN_WEEKS} weeks of training bars before an anchor in "
                             f"[{start}, {end}]")
        return WalkForward(VolForecast(pd.concat(frames, ignore_index=True), failed), tuple(states))

    def _walk_symbol(self, s: str, panels: Mapping[str, pd.DataFrame], calendar: MarketCalendar, mode: NextBars,
                     start: pd.Timestamp, end: pd.Timestamp, marks: pd.DatetimeIndex, states: list[VolState],
                     caches: list[_CrossCache], seed_state: VolState | None,
                     record: bool) -> tuple[pd.DataFrame | None, VolState | None]:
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
        return cls(config, state, previous)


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
