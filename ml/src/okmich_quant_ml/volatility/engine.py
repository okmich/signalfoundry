"""``VolConfig`` and ``VolEngine``: one engine and one code path for research and live.

``fit`` learns a frozen ``VolState`` at a refit anchor; ``forecast`` reads it; ``walk_forward`` is the same calls in a
loop over the refit grid and the only research entry point. This build stage carries F1 (HAR seasonal); the ridge
forecasters and the books are added by later build steps of the promotion spec.
"""
from __future__ import annotations

import enum
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Mapping

import numpy as np
import pandas as pd

from okmich_quant_ml.volatility.errors import PanelError, VolError
from okmich_quant_ml.volatility.forecasters import Horizon, SymbolFit, deseasonalised, fit_symbol, forward_sum
from okmich_quant_ml.volatility.forecasters import predict_linear
from okmich_quant_ml.volatility.instruments import FXPIG_INSTRUMENTS, Instrument
from okmich_quant_ml.volatility.schedule import (REFIT_DAYS, TRAIN_MONTHS, NextBars, ScheduledProfileSum, anchors,
                                                 due_anchor, train_start)
from okmich_quant_ml.volatility.state import VolState

HOUR = pd.Timedelta(hours=1)
FORECAST_COLUMNS = ["symbol", "bar", "horizon", "variance", "vol", "expected", "rv_star", "surprise", "model",
                    "available_at"]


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
        payload = {"symbols": self.symbols, "horizons": [str(h) for h in self.horizons],
                   "forecaster": {s: {str(h): str(k) for h, k in v.items()} for s, v in self.forecaster.items()},
                   "train_months": self.train_months, "refit_days": self.refit_days}
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]


@dataclass(frozen=True)
class VolForecast:
    """One row per symbol × bar × horizon (spec §4.5); ``realised`` (V_{t,h}) is filled where it is known."""

    frame: pd.DataFrame

    def wide(self, column: str = "variance") -> pd.DataFrame:
        return self.frame.pivot_table(index=["symbol", "bar"], columns="horizon", values=column, observed=True)

    def features(self) -> pd.DataFrame:
        """The columns a strategy joins, indexed by ``available_at`` (join as-of backward on the decision time)."""
        wide = self.frame.pivot_table(index=["symbol", "available_at"], columns="horizon", values="variance",
                                      observed=True)
        wide.columns = [f"var_{c}" for c in wide.columns]
        extra = self.frame.drop_duplicates(["symbol", "available_at"]).set_index(["symbol", "available_at"])
        return wide.join(extra[["expected", "rv_star", "surprise"]]).reset_index().set_index("available_at")


@dataclass(frozen=True)
class WalkForward:
    forecasts: VolForecast
    states: tuple[VolState, ...]


def _rows(panel: pd.DataFrame, inst: Instrument, fit: SymbolFit, p0: int, p1: int, horizons: tuple[Horizon, ...],
          next_bars: NextBars) -> pd.DataFrame:
    """Forecasts for panel rows [p0, p1) from one refit's ``fit``."""
    if p0 >= p1:
        return pd.DataFrame(columns=FORECAST_COLUMNS)
    week = inst.bars_per_week
    h_max = max(h.bars(inst) for h in horizons)
    lo = max(0, p0 - week - 1)
    hi = min(len(panel), p1 + h_max + 1)
    x, s, rv_star = deseasonalised(panel, fit, lo, hi, inst)
    xa = x.to_numpy()
    idx = panel.index[lo:hi]
    rv = panel["rv"].to_numpy(dtype=np.float64)[lo:hi]
    rows = np.arange(p0 - lo, p1 - lo)
    prev = rows - 1
    sched = None
    if next_bars is NextBars.SCHEDULE:
        sched = ScheduledProfileSum(inst, fit.profile.expected, idx[max(prev[0], 0)], idx[rows[-1]])
    s_series = pd.Series(s, index=idx)
    frames = []
    surprise = np.full(len(rows), np.nan)
    for hz in horizons:
        h = hz.bars(inst)
        if next_bars is NextBars.PANEL:
            big = forward_sum(s_series, h).to_numpy()
            big_rows = big[rows]
            big_prev = np.where(prev >= 0, big[np.maximum(prev, 0)], np.nan)
        else:
            big_rows = sched.sum_next(idx[rows], h)
            big_prev = np.where(prev >= 0, sched.sum_next(idx[np.maximum(prev, 0)], h), np.nan)
        hf = fit.har[hz]
        pred = big_rows * np.exp(predict_linear(hf.beta, xa[rows])) * hf.smear
        if hz is Horizon.H1:
            f_prev = big_prev * np.exp(predict_linear(hf.beta, xa[np.maximum(prev, 0)])) * hf.smear
            surprise = np.where(prev >= 0, rv[rows] / f_prev, np.nan)
        realised = forward_sum(pd.Series(rv, index=idx), h).to_numpy()[rows]
        frames.append(pd.DataFrame({"symbol": fit.symbol, "bar": idx[rows], "horizon": str(hz), "variance": pred,
                                    "realised": realised}))
    out = pd.concat(frames, ignore_index=True)
    out["vol"] = np.sqrt(out["variance"])
    per_bar = pd.DataFrame({"bar": idx[rows], "expected": s[rows], "rv_star": rv_star[rows], "surprise": surprise})
    out = out.merge(per_bar, on="bar", how="left")
    out["model"] = str(ForecasterKind.HAR_SEASONAL)
    out["available_at"] = out["bar"] + HOUR
    return out[FORECAST_COLUMNS + ["realised"]]


class VolEngine:
    def __init__(self, config: VolConfig, state: VolState | None = None):
        self.config = config
        self.state = state

    # -- refit ----------------------------------------------------------------------------------------------------
    def _fit_at(self, panels: dict[str, pd.DataFrame], anchor: pd.Timestamp, refit_index: int) -> VolState:
        fits = {}
        for s in self.config.symbols:
            if s not in panels:
                raise PanelError(f"no panel for {s}")
            cfg = self.config
            f = fit_symbol(panels[s], cfg.instruments[s], anchor, cfg.horizons, cfg.train_months)
            if f is not None:
                fits[s] = f
        return VolState(anchor, train_start(anchor, self.config.train_months), refit_index, self.config.digest(), fits)

    def fit(self, panels: dict[str, pd.DataFrame], as_of: pd.Timestamp) -> "VolEngine":
        """A new engine holding the state fitted on the ``train_months`` before ``as_of`` (use a grid anchor, see
        ``due_anchor``). Rows at or after ``as_of`` are never read."""
        index = 0 if self.state is None else self.state.refit_index + 1
        return VolEngine(self.config, self._fit_at(panels, as_of, index))

    def due_anchor(self, now: pd.Timestamp) -> pd.Timestamp | None:
        """The grid anchor a refit is owed for, or None when the held state is already at it."""
        a = due_anchor(now, self.config.refit_days)
        return None if self.state is not None and self.state.anchor >= a else a

    # -- forecasts ------------------------------------------------------------------------------------------------
    def forecast(self, panels: dict[str, pd.DataFrame], at: pd.Timestamp | None = None) -> VolForecast:
        """Forecasts made with the latest closed bar at or before ``at`` (default: the last bar), from the held state,
        on the trading schedule."""
        if self.state is None:
            raise VolError("fit or load a state first")
        frames = []
        for s, fit in self.state.fits.items():
            panel = panels[s]
            p = len(panel) if at is None else int(panel.index.searchsorted(at, side="right"))
            if p == 0 or panel.index[p - 1] < self.state.anchor - pd.Timedelta(days=7):
                continue
            frames.append(_rows(panel, self.config.instruments[s], fit, p - 1, p, self.config.horizons,
                                NextBars.SCHEDULE))
        return VolForecast(pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=FORECAST_COLUMNS))

    def walk_forward(self, panels: dict[str, pd.DataFrame], start: pd.Timestamp, end: pd.Timestamp | None = None,
                     next_bars: NextBars | None = None) -> WalkForward:
        """Refit on the grid, forecast only out of sample: every origin in [start, end] uses the state of the latest
        anchor at or before it. ``next_bars`` defaults to the config's; ``NextBars.PANEL`` is the study's convention."""
        mode = self.config.next_bars if next_bars is None else next_bars
        last = max(panels[s].index[-1] for s in self.config.symbols)
        end = last if end is None else min(end, last)
        marks = anchors(start, end, self.config.refit_days)
        states, frames = [], []
        for k, (a, b) in enumerate(zip(marks[:-1], marks[1:])):
            state = self._fit_at(panels, a, k)
            states.append(state)
            for s, fit in state.fits.items():
                idx = panels[s].index
                p0 = max(int(idx.searchsorted(a)), int(idx.searchsorted(start)))
                p1 = min(int(idx.searchsorted(b)), int(idx.searchsorted(end, side="right")))
                frames.append(_rows(panels[s], self.config.instruments[s], fit, p0, p1, self.config.horizons, mode))
        frame = pd.concat([f for f in frames if len(f)], ignore_index=True)
        return WalkForward(VolForecast(frame), tuple(states))

    # -- persistence ----------------------------------------------------------------------------------------------
    def save(self, directory: Path) -> Path:
        if self.state is None:
            raise VolError("nothing to save: no state")
        return self.state.save(directory)

    @classmethod
    def load(cls, config: VolConfig, directory: Path) -> "VolEngine":
        """The engine with the latest state saved under ``directory`` (one subfolder per anchor)."""
        subdirs = sorted(p for p in Path(directory).iterdir() if p.is_dir())
        if not subdirs:
            raise VolError(f"no saved state under {directory}")
        return cls(config, VolState.load(subdirs[-1]))
