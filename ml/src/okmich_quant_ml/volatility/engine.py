"""``VolConfig`` and ``VolEngine``: one engine and one code path for research and live.

``fit`` learns a frozen ``VolState`` at a refit anchor; ``forecast`` reads it; ``walk_forward`` is the same calls in a
loop over the refit grid and the only research entry point. This build stage carries F1 (HAR seasonal); the ridge
forecasters and the books are added by later build steps of the promotion spec.

Time contract (spec §4.7):
- A bar is stamped at its open and closes an hour later. ``fit(as_of)`` reads only bars closed by ``as_of``, and
  ``forecast(at)`` forecasts from the latest bar closed by ``at``, so a bar still forming is never read.
- The forecast for bar t uses the state of the latest anchor at or before t, in live and in walk-forward alike. The bar
  that closes at an anchor is still forecast by the state before it, which is why the engine holds the previous state.
- A state older than 56 days at the decision time raises ``StaleStateError``.
- ``fit`` keeps the two latest anchors among the held states and the new fit: a fit after the held state makes that
  state the previous one, a fit at a held anchor replaces it, and a fit between the two held anchors replaces the
  previous state. A fit before the previous state raises ``ValueError``.
- One symbol never stops the others. A refit records each symbol it cannot fit, and why, in ``VolState.skipped``;
  ``fit`` raises ``PanelError`` only when no symbol can be fitted. ``forecast`` returns the symbols it could forecast
  and puts each other symbol's error in ``VolForecast.failed``; it raises (the first symbol's error) only when no
  symbol could be forecast.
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
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType

import numpy as np
import pandas as pd

from okmich_quant_core.market_session import to_utc
from okmich_quant_ml.volatility.errors import PanelError, StaleDataError, StaleStateError, StateMismatchError, VolError
from okmich_quant_ml.volatility.forecasters import (MIN_TRAIN_WEEKS, Horizon, SymbolFit, deseasonalised, fit_symbol,
                                                    forward_sum, predict_linear)
from okmich_quant_ml.volatility.instruments import FXPIG_INSTRUMENTS, Instrument
from okmich_quant_ml.volatility.schedule import (ANCHOR_ORIGIN, HOUR, REFIT_DAYS, TRAIN_MONTHS, NextBars, ScheduleGrid,
                                                 anchors, due_anchor, previous_anchor, train_start)
from okmich_quant_ml.volatility.state import VolState, saved_states

MAX_STATE_AGE = pd.Timedelta(days=56)
NO_BAR = np.iinfo(np.int64).min
FORECAST_COLUMNS = ["symbol", "bar", "horizon", "variance", "vol", "expected", "rv_star", "surprise", "model",
                    "available_at", "next_bar"]


class ForecasterKind(enum.StrEnum):
    HAR_SEASONAL = "har_seasonal"
    RIDGE_POOLED = "ridge_pooled"
    RIDGE_OWN = "ridge_own"


BUILT = frozenset({ForecasterKind.HAR_SEASONAL})


@dataclass(frozen=True)
class VolConfig:
    symbols: tuple[str, ...]
    forecaster: Mapping[str, Mapping[Horizon, ForecasterKind]] = field(default_factory=dict)
    instruments: Mapping[str, Instrument] = field(default_factory=lambda: FXPIG_INSTRUMENTS)
    horizons: tuple[Horizon, ...] = (Horizon.H1, Horizon.H4, Horizon.DAY)
    train_months: int = TRAIN_MONTHS
    refit_days: int = REFIT_DAYS
    next_bars: NextBars = NextBars.SCHEDULE
    anchor_origin: pd.Timestamp = ANCHOR_ORIGIN       # the refit grid: anchor_origin + k * refit_days
    max_missing_hours: int = 2                        # scheduled hours a live forecast tolerates without a bar

    def __post_init__(self) -> None:
        if not self.symbols or len(set(self.symbols)) != len(self.symbols):
            raise ValueError("symbols must be a non-empty tuple of distinct names")
        missing = [s for s in self.symbols if s not in self.instruments]
        if missing:
            raise ValueError(f"no Instrument for {missing}")
        if not self.horizons or any(not isinstance(h, Horizon) for h in self.horizons):
            raise ValueError("horizons must be Horizon members")
        if self.train_months < 1 or self.refit_days < 1:
            raise ValueError("train_months and refit_days must be positive")
        if not isinstance(self.next_bars, NextBars):
            raise ValueError("next_bars must be a NextBars member")
        if self.anchor_origin.tz is None:
            raise ValueError("anchor_origin must be timezone-aware")
        if self.max_missing_hours < 0:
            raise ValueError("max_missing_hours must be non-negative")
        chosen = {s: {h: ForecasterKind(k) for h, k in self.forecaster.get(s, {}).items()} for s in self.symbols}
        for s, by_h in chosen.items():
            for h in self.horizons:
                by_h.setdefault(h, ForecasterKind.HAR_SEASONAL)
            unbuilt = {k for k in by_h.values() if k not in BUILT}
            if unbuilt:
                raise NotImplementedError(f"{s}: {sorted(unbuilt)} arrive with build step 3 of the promotion")
        object.__setattr__(self, "forecaster", MappingProxyType({s: MappingProxyType(v) for s, v in chosen.items()}))
        object.__setattr__(self, "instruments", MappingProxyType(dict(self.instruments)))

    def digest(self) -> str:
        """Hash of every setting a fitted state depends on, the instrument definitions included."""
        payload = {"symbols": list(self.symbols), "horizons": [str(h) for h in self.horizons],
                   "forecaster": {s: {str(h): str(k) for h, k in v.items()} for s, v in self.forecaster.items()},
                   "instruments": {s: self.instruments[s].to_record() for s in self.symbols},
                   "train_months": self.train_months, "refit_days": self.refit_days,
                   "anchor_origin": self.anchor_origin.tz_convert("UTC").isoformat()}
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]


@dataclass(frozen=True)
class VolForecast:
    """One row per symbol × bar × horizon (spec §4.5); ``walk_forward`` adds ``realised`` (V_{t,h}). ``failed`` maps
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
class _Block:
    """Forecasts for the contiguous panel rows ``positions`` from one fit."""

    positions: np.ndarray
    bars: pd.DatetimeIndex
    variance: dict[Horizon, np.ndarray]
    realised: dict[Horizon, np.ndarray]
    expected: np.ndarray
    rv_star: np.ndarray
    rv: np.ndarray
    target: np.ndarray               # the bar each 1-step forecast is for (UTC ns; NO_BAR when unknown)


def _block(panel: pd.DataFrame, inst: Instrument, fit: SymbolFit, p0: int, p1: int, horizons: tuple[Horizon, ...],
           mode: NextBars, grid: ScheduleGrid | None, with_realised: bool) -> _Block:
    """Forecasts for panel rows [p0, p1) from ``fit``; the HAR inputs read the week of rows before p0."""
    week = inst.bars_per_week
    h_max = max(h.bars(inst) for h in horizons)
    lo = max(0, p0 - week - 1)
    hi = min(len(panel), p1 + h_max + 1)
    x, s, rv_star = deseasonalised(panel, fit, lo, hi, inst)
    idx = panel.index[lo:hi].as_unit("ns")
    rv = panel["rv"].to_numpy(dtype=np.float64)[lo:hi]
    rows = np.arange(p0 - lo, p1 - lo)
    bars = idx[rows]
    xa = x[rows]
    if mode is NextBars.SCHEDULE:
        s_grid = fit.profile.expected(grid.clock)
        rv_grid = None
        if with_realised:
            rv_all = pd.Series(panel["rv"].to_numpy(dtype=np.float64), index=panel.index.as_unit("ns"))
            rv_grid = rv_all.reindex(grid.grid).to_numpy()
        target = grid.next_bar(bars)
    else:
        s_series, rv_series = pd.Series(s, index=idx), pd.Series(rv, index=idx)
        nxt = rows + 1
        target = np.where(nxt < len(idx), idx.asi8[np.minimum(nxt, len(idx) - 1)], NO_BAR)
    variance, realised = {}, {}
    for hz in horizons:
        h = hz.bars(inst)
        if mode is NextBars.SCHEDULE:
            big = grid.sum_next(s_grid, bars, h)
            if with_realised:
                realised[hz] = grid.sum_next(rv_grid, bars, h)
        else:
            big = forward_sum(s_series, h).to_numpy()[rows]
            if with_realised:
                realised[hz] = forward_sum(rv_series, h).to_numpy()[rows]
        hf = fit.har[hz]
        variance[hz] = big * np.exp(predict_linear(hf.beta, xa)) * hf.smear
    return _Block(np.arange(p0, p1), bars, variance, realised, s[rows], rv_star[rows], rv[rows], target)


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
    variance = np.concatenate([np.concatenate([b.variance[hz] for b in blocks])[lead:] for hz in horizons])
    bar = np.tile(bars.asi8[lead:], k_h)
    columns = {"symbol": np.full(n * k_h, symbol, dtype=object),
               "bar": pd.DatetimeIndex(bar).tz_localize("UTC"),
               "horizon": np.repeat(np.array([str(hz) for hz in horizons], dtype=object), n),
               "variance": variance, "vol": np.sqrt(variance),
               "expected": np.tile(np.concatenate([b.expected for b in blocks])[lead:], k_h),
               "rv_star": np.tile(np.concatenate([b.rv_star for b in blocks])[lead:], k_h),
               "surprise": np.tile(surprise[lead:], k_h),
               "model": np.full(n * k_h, str(ForecasterKind.HAR_SEASONAL), dtype=object),
               "available_at": pd.DatetimeIndex(bar + HOUR.value).tz_localize("UTC"),
               "next_bar": pd.DatetimeIndex(np.tile(nxt, k_h)).tz_localize("UTC")}
    if with_realised:
        columns["realised"] = np.concatenate([np.concatenate([b.realised[hz] for b in blocks])[lead:]
                                              for hz in horizons])
    return pd.DataFrame(columns)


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
    def _fit_at(self, panels: Mapping[str, pd.DataFrame], anchor: pd.Timestamp, refit_index: int) -> VolState:
        """The state at ``anchor``: a fit for every symbol that supports one, the reason for every other symbol."""
        cfg = self.config
        fits, skipped = {}, {}
        for s in cfg.symbols:
            if s not in panels:
                skipped[s] = "no panel"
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
        return VolState(anchor, train_start(anchor, cfg.train_months), refit_index, cfg.digest(), fits,
                        skipped=skipped)

    def _fit_some(self, panels: Mapping[str, pd.DataFrame], anchor: pd.Timestamp, refit_index: int) -> VolState:
        state = self._fit_at(panels, anchor, refit_index)
        if not state.fits:
            raise PanelError(f"no symbol can be fitted at {anchor}: {dict(state.skipped)}")
        return state

    def _utc(self, ts: pd.Timestamp | str | None) -> pd.Timestamp:
        """A caller's time in UTC, read by its timezone (naive: UTC); None is now."""
        if ts is None:
            return pd.Timestamp.now(tz="UTC")
        return to_utc(pd.Timestamp(ts))

    def fit(self, panels: Mapping[str, pd.DataFrame], as_of: pd.Timestamp) -> "VolEngine":
        """A new engine with the state fitted on the bars closed by ``as_of`` in the ``train_months`` before it (use
        a grid anchor, see ``due_anchor``). It keeps the two latest anchors among the held states and the new one: after
        the held state, the held state becomes the previous one; at a held anchor, the new fit replaces that state;
        between the previous and the held anchor, it replaces the previous state. Before the previous state it raises
        ``ValueError``. A symbol that cannot be fitted is skipped and named in ``state.skipped``; ``PanelError`` when no
        symbol can be fitted."""
        as_of = self._utc(as_of)
        held, prev = self.state, self.previous
        if held is None:
            new = self._fit_some(panels, as_of, 0)
            return self._holding(new, None, new)
        if as_of > held.anchor:
            new = self._fit_some(panels, as_of, held.refit_index + 1)
            return self._holding(new, held, new)
        if as_of == held.anchor:
            new = self._fit_some(panels, as_of, held.refit_index)
            return self._holding(new, prev, new)
        if prev is not None and as_of < prev.anchor:
            raise ValueError(f"as_of {as_of} is before both held states ({prev.anchor}, {held.anchor}); start an engine "
                             f"from the states of that time instead")
        index = prev.refit_index if prev is not None and as_of == prev.anchor else held.refit_index - 1
        new = self._fit_some(panels, as_of, index)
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

    # -- forecasts ------------------------------------------------------------------------------------------------
    def forecast(self, panels: Mapping[str, pd.DataFrame], at: pd.Timestamp | None = None,
                 closures: Mapping[str, pd.DataFrame] | None = None, emitted: VolForecast | None = None) -> VolForecast:
        """Forecasts from the latest bar closed by ``at`` (default: the system clock; a naive time is taken as UTC) for
        every configured symbol, on the trading schedule less ``closures`` (per symbol, [start, end) windows).
        ``emitted`` is what an earlier call returned (live: the previous call, or the forecast log after a restart):
        ``surprise`` then divides by the 1-step forecast actually issued at the previous kept bar; a symbol without that
        row in ``emitted`` recomputes it from the state live for that bar.

        A symbol that cannot be forecast leaves the result and its error goes in ``failed``: ``StaleDataError`` when more
        than ``max_missing_hours`` scheduled hours have closed since its latest bar (a stopped feed), ``PanelError`` for
        no panel, no closed bar or no fit in the state, ``StateMismatchError`` or ``StaleStateError`` when no usable state
        was live for its bar. When no symbol can be forecast, the first symbol's error is raised."""
        if self.state is None:
            raise VolError("fit or load a state first")
        at = self._utc(at)
        closures = closures or {}
        frames, failed = [], {}
        for s in self.config.symbols:
            try:
                frames.append(self._forecast_symbol(s, panels, at, closures.get(s), emitted))
            except VolError as exc:
                failed[s] = exc
        if not frames:
            first = failed[self.config.symbols[0]]
            if len(failed) > 1:
                first.add_note("every symbol failed: " + "; ".join(f"{s}: {e}" for s, e in failed.items()))
            raise first
        return VolForecast(pd.concat(frames, ignore_index=True), failed)

    def _forecast_symbol(self, s: str, panels: Mapping[str, pd.DataFrame], at: pd.Timestamp,
                         closures: pd.DataFrame | None, emitted: VolForecast | None) -> pd.DataFrame:
        if s not in panels:
            raise PanelError(f"no panel for {s}")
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
        if at - state.anchor > MAX_STATE_AGE:
            raise StaleStateError(f"the state anchored at {state.anchor} is {at - state.anchor} old at {at} (limit "
                                  f"{MAX_STATE_AGE.days} days)")
        fit = state.fits.get(s)
        if fit is None:
            reason = state.skipped.get(s, "not fitted")
            raise PanelError(f"{s}: the state anchored at {state.anchor} holds no fit ({reason})")
        grid = ScheduleGrid(inst, idx[max(p - 2, 0)], max(bar, at), closures)
        missed = int(grid.grid.searchsorted(at - HOUR, side="right") - grid.grid.searchsorted(bar, side="right"))
        if missed > self.config.max_missing_hours:
            raise StaleDataError(f"{s}: the latest closed bar opened at {bar}; {missed} scheduled hours have closed "
                                 f"since, by {at} (limit {self.config.max_missing_hours}): the feed has stopped")
        horizons = self.config.horizons
        seed = _emitted_h1(emitted, s, idx[p - 2]) if emitted is not None and p >= 2 else None
        if seed is not None:
            block = _block(panel, inst, fit, p - 1, p, horizons, NextBars.SCHEDULE, grid, False)
            return _assemble(s, [block], horizons, 0, False, seed)
        blocks, lead, q0 = [], 0, p - 1
        if p >= 2:
            prev_state = self._active(idx[p - 2])
            prev_fit = None if prev_state is None else prev_state.fits.get(s)
            if prev_fit is fit:
                q0, lead = p - 2, 1
            elif prev_fit is not None:
                blocks.append(_block(panel, inst, prev_fit, p - 2, p - 1, horizons, NextBars.SCHEDULE, grid, False))
                lead = 1
        blocks.append(_block(panel, inst, fit, q0, p, horizons, NextBars.SCHEDULE, grid, False))
        return _assemble(s, blocks, horizons, lead, False)

    def walk_forward(self, panels: Mapping[str, pd.DataFrame], start: pd.Timestamp, end: pd.Timestamp | None = None,
                     next_bars: NextBars | None = None,
                     closures: Mapping[str, pd.DataFrame] | None = None) -> WalkForward:
        """Refit on the grid and forecast only out of sample: every origin in [start, end] uses the state of the latest
        anchor at or before it. ``next_bars`` defaults to the config's; ``NextBars.PANEL`` is the study's convention
        (``closures`` apply to ``NextBars.SCHEDULE`` only). A symbol without a panel, with an empty one or with no
        forecast in the run is named in ``forecasts.failed``; ``PanelError`` when no symbol has a forecast."""
        mode = self.config.next_bars if next_bars is None else next_bars
        start = self._utc(start)
        end = None if end is None else self._utc(end)
        failed: dict[str, VolError] = {}
        for s in self.config.symbols:
            if s not in panels:
                failed[s] = PanelError(f"no panel for {s}")
            elif len(panels[s]) == 0:
                failed[s] = PanelError(f"{s}: the panel is empty")
        usable = [s for s in self.config.symbols if s not in failed]
        if not usable:
            raise PanelError(f"no usable panel: {'; '.join(str(e) for e in failed.values())}")
        closures = closures or {}
        last = max(panels[s].index[-1] for s in usable)
        end = last if end is None else min(end, last)
        marks = anchors(start, end, self.config.refit_days, self.config.anchor_origin)
        windows = list(zip(marks[:-1], marks[1:]))
        states = tuple(self._fit_at(panels, a, k) for k, (a, _) in enumerate(windows))
        seed_state = None                                    # the anchor before the first window, fitted on demand
        frames = []
        for s in usable:
            panel, inst = panels[s], self.config.instruments[s]
            idx = panel.index
            grid = None
            if mode is NextBars.SCHEDULE:
                first = int(idx.searchsorted(max(marks[0], start)))
                grid = ScheduleGrid(inst, idx[max(first - 1, 0)], end, closures.get(s))
            blocks, lead = [], 0
            for k, (state, (a, b)) in enumerate(zip(states, windows)):
                fit = state.fits.get(s)
                p0 = max(int(idx.searchsorted(a)), int(idx.searchsorted(start)))
                p1 = min(int(idx.searchsorted(b)), int(idx.searchsorted(end, side="right")))
                if fit is None or p0 >= p1:
                    continue
                if not blocks and p0 > 0:                    # the bar before the first origin: its 1-step forecast,
                    before = idx[p0 - 1]                     # from the state live for it, as live holds it
                    if before >= a:
                        p0, lead = p0 - 1, 1
                    else:
                        prior_anchor = previous_anchor(a, self.config.refit_days)                   # same grid
                        if k == 0 and seed_state is None and before >= prior_anchor:
                            seed_state = self._fit_at(panels, prior_anchor, -1)
                        prior = seed_state if k == 0 else states[k - 1]
                        prior_fit = None if prior is None or before < prior.anchor else prior.fits.get(s)
                        if prior_fit is not None:
                            blocks.append(_block(panel, inst, prior_fit, p0 - 1, p0, self.config.horizons, mode,
                                                 grid, True))
                            lead = 1
                blocks.append(_block(panel, inst, fit, p0, p1, self.config.horizons, mode, grid, True))
            if blocks:
                frames.append(_assemble(s, blocks, self.config.horizons, lead, True))
            else:
                reasons = sorted({st.skipped[s] for st in states if s in st.skipped})
                failed[s] = PanelError(f"{s}: no forecast in [{start}, {end}]: {'; '.join(reasons) or 'no bars'}")
        if not frames:
            raise PanelError(f"no symbol has {MIN_TRAIN_WEEKS} weeks of training bars before an anchor in "
                             f"[{start}, {end}]")
        return WalkForward(VolForecast(pd.concat(frames, ignore_index=True), failed), states)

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
        config, the one before it. Raises ``StateMismatchError`` when the latest does not belong to ``config``."""
        paths = saved_states(directory)
        if not paths:
            raise VolError(f"no saved state under {directory}")
        state = VolState.load(paths[-1])
        previous = VolState.load(paths[-2]) if len(paths) > 1 else None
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
