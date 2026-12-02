"""The monitors.

- **Ridge still earning:** the 13-week QLIKE of the configured ridge (F2, or F3) over F1's at 1h, scored on the
  scheduled 1h outcomes closed by the monitor's time. A week (7 days counted back from that time) counts when at least
  80% of its scheduled outcomes have a paired score: both forecasts and the realised RV. With 12 of the 13 weeks
  counted, a ratio above the class's test-window 95th percentile (fx 1.085, index 1.018, metal 1.064, crypto 0.991)
  flags, and with ``Fallback.AUTO`` the symbol switches to F1 (forecasts and the V3 span). The pause clears when the
  13-week ratio is back at or under the threshold and the forecasts of states newer than the pause count in at least
  4 weeks with a QLIKE no worse than F1's over them: evidence from the new model, on the window the threshold was
  calibrated for. Short of that history the monitor waits.
- **Book on target:** the rolling 4-week median of the weekly risk ratio q of the positions actually held (the
  confirmed fills, not the instructions), over the weeks the book held a position from their start and whose panel
  holds at least 80% of their scheduled bars (a week of a few bars is one or two squared returns: unbiased, since the
  moves across missing hours are in the next bar's gap, but far too noisy for a median of four). Outside the class
  band (fx 0.831-1.059, index 0.794-1.095, metal 0.857-1.115, crypto 0.859-1.045) it flags: check the fills, the feed
  and the clock before the model. With fewer than 4 such weeks it waits.
- **State freshness:** the last refit older than 35 days flags; older than two refit periods raises
  ``StaleStateError``.

The thresholds and bands are measured on this toolkit's own forecasts and books over 2025-03-03 to 2026-10-29, on 17
FXPIG symbols (11 FX, 5 indices, silver) and, for crypto, on BTC and ETH: the ridge's as the 95th percentile of every
13-week window's ratio pooled per class, the book's as the 5th-95th percentiles of the 4-week median q of the daily
book (V1). The metal values rest on silver alone.

The monitors read the forecast rows and the confirmed position changes the live system kept and passes in, as they
stood at the monitor's time (rows issued, positions effective by then), with the state live then; where the live
system keeps them is its own business. A forecast row is evidence only when it was issued before its outcome bar
closed: its bars are fixed at its bar, but the release calendar, the closures and late basket bars are read at the
call, so a row issued after the outcome could carry a calendar revised after the fact. Of the rows eligible for one
outcome, the latest issued is scored.
"""
from __future__ import annotations

import enum
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType

import numpy as np
import pandas as pd

from okmich_quant_ml.volatility.instruments import AssetClass

RIDGE_QLIKE_RATIO: Mapping[AssetClass, float] = MappingProxyType({
    AssetClass.FX: 1.085, AssetClass.INDEX: 1.018, AssetClass.METAL: 1.064, AssetClass.CRYPTO: 0.991})
BOOK_Q_BAND: Mapping[AssetClass, tuple[float, float]] = MappingProxyType({
    AssetClass.FX: (0.831, 1.059), AssetClass.INDEX: (0.794, 1.095), AssetClass.METAL: (0.857, 1.115),
    AssetClass.CRYPTO: (0.859, 1.045)})
RIDGE_WINDOW = pd.Timedelta(weeks=13)
WEEK = pd.Timedelta(days=7)
WEEK_COVERAGE = 0.80          # a week counts when this share of its scheduled 1h outcomes has a paired score
RIDGE_MIN_WEEKS = 12          # counted weeks of the 13 before the ridge monitor acts
FRESH_WEEKS = 4               # counted weeks of a newer state's forecasts before a pause clears (one refit period)
BOOK_WEEKS = 4
REFIT_FLAG_AGE = pd.Timedelta(days=35)
FLAG_COLUMNS = ["symbol", "monitor", "value", "low", "high", "action"]


class Monitor(enum.StrEnum):
    RIDGE = "ridge_still_earning"
    BOOK = "book_on_target"
    FRESHNESS = "state_freshness"


class Action(enum.StrEnum):
    OK = "ok"
    FLAG = "flag"
    FALL_BACK = "fall back to F1"
    CLEARED = "back on the ridge"
    WAIT = "wait"                             # too little scored history to act on (a pause stays as it is)


@dataclass(frozen=True)
class MonitorReport:
    """``flags``: one row per symbol and monitor (``FLAG_COLUMNS``); ``paused``: the symbols on F1 because the ridge
    monitor tripped, with the anchor of the state live when it did (a later refit's clear lifts it); ``at``: the time
    the monitors were run at, from which the pauses hold."""

    flags: pd.DataFrame
    paused: Mapping[str, pd.Timestamp] = field(default_factory=dict)
    at: pd.Timestamp | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "paused", MappingProxyType(dict(self.paused)))


def qlike(realised: np.ndarray, forecast: np.ndarray) -> np.ndarray:
    """Patton's QLIKE, v/f - ln(v/f) - 1 (zero at a perfect forecast)."""
    ratio = np.asarray(realised, dtype=np.float64) / np.asarray(forecast, dtype=np.float64)
    return ratio - np.log(ratio) - 1.0


def _scored(rows: pd.DataFrame) -> np.ndarray:
    """Rows with a positive realised value and both forecasts."""
    if rows.empty:
        return np.zeros(len(rows), dtype=bool)
    v = rows["realised"].to_numpy(dtype=np.float64)
    return (np.isfinite(v) & (v > 0) & np.isfinite(rows["variance_ridge"].to_numpy(dtype=np.float64))
            & np.isfinite(rows["variance_f1"].to_numpy(dtype=np.float64)))


def ridge_ratio(rows: pd.DataFrame) -> float:
    """Mean QLIKE of the ridge's forecasts over F1's on the same 1h rows (columns ``variance_ridge``, ``variance_f1``,
    ``realised``), whichever was issued; NaN without a scored row."""
    ok = _scored(rows)
    if not ok.any():
        return float("nan")
    v = rows["realised"].to_numpy(dtype=np.float64)[ok]
    ridge = np.mean(qlike(v, rows["variance_ridge"].to_numpy(dtype=np.float64)[ok]))
    f1 = np.mean(qlike(v, rows["variance_f1"].to_numpy(dtype=np.float64)[ok]))
    return float(ridge / f1) if f1 > 0 else float("nan")


def paired(rows: pd.DataFrame) -> pd.DataFrame:
    """The rows with a paired score: a positive realised value and both forecasts."""
    return rows[_scored(rows)]


def counted_weeks(outcomes: pd.DatetimeIndex, scored: pd.DatetimeIndex, at: pd.Timestamp,
                  weeks: int = RIDGE_WINDOW // WEEK) -> int:
    """Weeks (7 days counted back from ``at``, ``weeks`` of them) in which the ``scored`` outcomes are at least
    ``WEEK_COVERAGE`` of the scheduled ``outcomes`` (bar opens closed by ``at``); a week without a scheduled outcome
    does not count."""
    def week_of(bars: pd.DatetimeIndex) -> np.ndarray:
        k = np.asarray((at - bars) // WEEK, dtype=np.int64)
        return k[(k >= 0) & (k < weeks)]

    scheduled = np.bincount(week_of(outcomes), minlength=weeks)
    got = np.bincount(week_of(scored[scored.isin(outcomes)]), minlength=weeks)
    return int(((scheduled > 0) & (got >= WEEK_COVERAGE * scheduled)).sum())


def week_coverage(start: pd.DatetimeIndex, end: pd.DatetimeIndex, kept: pd.DatetimeIndex,
                  scheduled: pd.DatetimeIndex) -> np.ndarray:
    """Per book week, bars in (start, end]: the share of its ``scheduled`` bars (opens) that are among the ``kept``
    ones; 0 for a week without a scheduled bar."""
    on = kept[kept.isin(scheduled)]
    n = scheduled.searchsorted(end, side="right") - scheduled.searchsorted(start, side="right")
    got = on.searchsorted(end, side="right") - on.searchsorted(start, side="right")
    return np.where(n > 0, got / np.maximum(n, 1), 0.0)


def book_q(weekly: pd.DataFrame) -> float:
    """The median weekly q over the last ``BOOK_WEEKS`` complete weeks; NaN with fewer."""
    q = weekly["q"].dropna()
    return float(q.iloc[-BOOK_WEEKS:].median()) if len(q) >= BOOK_WEEKS else float("nan")
