"""The monitors (spec §3.9) and the live log they read.

- **Ridge still earning:** the rolling 13-week QLIKE of the configured ridge (F2, or F3) over F1's at 1h. Above the
  class's test-window 95th percentile (fx 1.07, index 1.01, metal 0.98, crypto 0.99) it flags, and with
  ``Fallback.AUTO`` the symbol switches to F1 (forecasts and the V3 span) until the monitor clears after a later refit.
  The thresholds are percentiles of 13-week ratios, so the monitor acts only when the scored forecasts span at least
  12 of the 13 weeks (a weekend or holiday at either edge allowed); until then it waits.
- **Book on target:** the rolling 4-week median of the weekly risk ratio q, over the weeks the book held a position
  from their start. Outside the class band (fx 0.83-1.06, index 0.79-1.10, metal 0.86-1.12, crypto 0.86-1.05) it
  flags: check the feed and the clock before the model. With fewer than 4 such weeks it waits.
- **State freshness:** the last refit older than 35 days flags; older than two refit periods raises
  ``StaleStateError``.

The bands are step 0's, measured on the 17 symbols and, for crypto, on BTC and ETH over the test window.

``ForecastLog`` keeps every forecast and book decision next to the state, one parquet file a month per kind, so the
monitors read what was actually issued; without a log the engine replays the last 13 weeks, sizing the book with the
held states' σ*².
"""
from __future__ import annotations

import enum
import os
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType

import numpy as np
import pandas as pd

from okmich_quant_ml.volatility.instruments import AssetClass

RIDGE_QLIKE_RATIO: Mapping[AssetClass, float] = MappingProxyType({
    AssetClass.FX: 1.07, AssetClass.INDEX: 1.01, AssetClass.METAL: 0.98, AssetClass.CRYPTO: 0.99})
BOOK_Q_BAND: Mapping[AssetClass, tuple[float, float]] = MappingProxyType({
    AssetClass.FX: (0.83, 1.06), AssetClass.INDEX: (0.79, 1.10), AssetClass.METAL: (0.86, 1.12),
    AssetClass.CRYPTO: (0.86, 1.05)})
RIDGE_WINDOW = pd.Timedelta(weeks=13)
RIDGE_MIN_SPAN = pd.Timedelta(weeks=12)       # the scored rows must span this much of the window to act on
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
    monitor tripped, with the anchor of the state live when it did (a later refit's clear lifts it)."""

    flags: pd.DataFrame
    paused: Mapping[str, pd.Timestamp] = field(default_factory=dict)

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


def scored_span(rows: pd.DataFrame) -> pd.Timedelta:
    """Time from the first scored row's bar to the last one's (zero with fewer than two)."""
    bars = pd.DatetimeIndex(rows["bar"])[_scored(rows)] if not rows.empty else pd.DatetimeIndex([])
    return bars.max() - bars.min() if len(bars) > 1 else pd.Timedelta(0)


def book_q(weekly: pd.DataFrame) -> float:
    """The median weekly q over the last ``BOOK_WEEKS`` complete weeks; NaN with fewer."""
    q = weekly["q"].dropna()
    return float(q.iloc[-BOOK_WEEKS:].median()) if len(q) >= BOOK_WEEKS else float("nan")


class ForecastLog:
    """Every issued forecast and book decision, one parquet file a month per kind under ``directory``; a row issued
    again for the same key replaces the earlier one. Writes go to a temporary file renamed into place."""

    FORECAST_KEY = ("symbol", "bar", "horizon")
    DECISION_KEY = ("symbol", "bar")

    def __init__(self, directory: Path):
        self.directory = Path(directory)

    def _append(self, kind: str, frame: pd.DataFrame, key: tuple[str, ...]) -> None:
        if frame.empty:
            return
        self.directory.mkdir(parents=True, exist_ok=True)
        month = pd.DatetimeIndex(frame["bar"]).tz_convert("UTC").tz_localize(None).to_period("M")
        for m, part in frame.groupby(month):
            path = self.directory / f"{kind}_{m}.parquet"
            old = pd.read_parquet(path) if path.exists() else None
            out = part if old is None else pd.concat([old, part], ignore_index=True)
            out = out.drop_duplicates(list(key), keep="last").sort_values(list(key[1:2]) + list(key[:1]), kind="stable")
            fd, tmp = tempfile.mkstemp(prefix=".partial-", suffix=".parquet", dir=self.directory)
            os.close(fd)
            try:
                out.reset_index(drop=True).to_parquet(tmp)
                os.replace(tmp, path)
            finally:
                if os.path.exists(tmp):
                    os.unlink(tmp)

    def append_forecasts(self, frame: pd.DataFrame) -> None:
        self._append("forecasts", frame, self.FORECAST_KEY)

    def append_decisions(self, frame: pd.DataFrame) -> None:
        self._append("decisions", frame, self.DECISION_KEY)

    def _read(self, kind: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
        months = pd.period_range(start.tz_convert("UTC").tz_localize(None).to_period("M"),
                                 end.tz_convert("UTC").tz_localize(None).to_period("M"), freq="M")
        parts = [pd.read_parquet(p) for m in months if (p := self.directory / f"{kind}_{m}.parquet").exists()]
        if not parts:
            return pd.DataFrame()
        out = pd.concat(parts, ignore_index=True)
        bars = pd.DatetimeIndex(out["bar"])
        return out[(bars >= start) & (bars <= end)].reset_index(drop=True)

    def forecasts(self, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
        return self._read("forecasts", start, end)

    def decisions(self, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
        return self._read("decisions", start, end)
