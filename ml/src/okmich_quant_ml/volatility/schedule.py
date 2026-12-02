"""Time structure: the refit grid, the training window and which bars count as "next".

Refit anchors sit every 28 days at Monday 00:00 New York on the study's grid (2025-03-03 + 28k days), so promoted
forecasts match the study's. A refit trains on the 12 months before its anchor.

Next bars (spec §2.6): every input about "the next h bars" (the profile sum S_{t,h} and the calendar inputs) uses the
instrument's trading schedule under ``NextBars.SCHEDULE``: every hour except the roll hour and masked slots, Sunday
18:00 → Friday 17:00 New York on non-crypto, every hour on crypto, less the venue closures the caller passes. That is
known at the decision time. The study used the next kept rows of the panel, which also skip thin, dropped or
holiday-closed hours; ``NextBars.PANEL`` reproduces it for parity with the study and is accepted by ``walk_forward``
only.

Closures are the caller's: venue holidays and early closes, as [start, end) windows (columns ``start`` and ``end``,
timezone-aware). An hour leaves the schedule when fewer than 50 of its minutes are open (it could not reach the 10
five-minute bars the panel keeps an hour with).
"""
from __future__ import annotations

import enum

import numpy as np
import pandas as pd

from okmich_quant_ml.volatility.clock import HOUR_CLOCK, ClockFields
from okmich_quant_ml.volatility.errors import ClockError
from okmich_quant_ml.volatility.instruments import Instrument
from okmich_quant_ml.volatility.panel import FIVE_MIN, MIN_SUB, NY, clock_arrays_of, kept_of

ANCHOR_ORIGIN = pd.Timestamp("2025-03-03 00:00", tz=NY)
REFIT_DAYS = 28
TRAIN_MONTHS = 12
HOUR = pd.Timedelta(hours=1)
MIN_OPEN = MIN_SUB * FIVE_MIN                      # an hour needs 50 open minutes to be scheduled
LOOKAHEAD = pd.Timedelta(days=14)                 # scheduled bars kept past the last origin (horizons + closures)
MAX_LOOKAHEAD = pd.Timedelta(days=180)            # how far a long closure may push the bars a forecast covers
LOOKBACK = pd.Timedelta(days=7)                   # and before the first, so each summed bar's gap to the last is known


class NextBars(enum.StrEnum):
    SCHEDULE = "schedule"            # causal: the instrument's trading schedule (live and research)
    PANEL = "panel"                  # the study's convention: the next kept rows (walk-forward parity only)


def anchors(start: pd.Timestamp, end: pd.Timestamp, refit_days: int = REFIT_DAYS,
            origin: pd.Timestamp = ANCHOR_ORIGIN) -> pd.DatetimeIndex:
    """Refit anchors in UTC: the grid point at or before ``start``, every ``refit_days`` after it, up to and including
    the first grid point past ``end`` (the last window's right edge)."""
    o = origin.tz_convert(NY).tz_localize(None)
    s = start.tz_convert(NY).tz_localize(None)
    e = end.tz_convert(NY).tz_localize(None)
    step = pd.Timedelta(days=refit_days)
    k0 = int(np.floor((s - o) / step))
    naive = pd.date_range(o + k0 * step, e + step, freq=f"{refit_days}D")
    return naive.tz_localize(NY).tz_convert("UTC")


def due_anchor(now: pd.Timestamp, refit_days: int = REFIT_DAYS, origin: pd.Timestamp = ANCHOR_ORIGIN) -> pd.Timestamp:
    """The latest grid anchor at or before ``now``."""
    return anchors(now, now, refit_days, origin)[0]


def previous_anchor(anchor: pd.Timestamp, refit_days: int = REFIT_DAYS) -> pd.Timestamp:
    """The grid anchor before ``anchor`` (``refit_days`` earlier on the New York wall clock, so a DST change between
    them does not move it off midnight)."""
    naive = anchor.tz_convert(NY).tz_localize(None) - pd.Timedelta(days=refit_days)
    return naive.tz_localize(NY).tz_convert("UTC")


def grid_index(anchor: pd.Timestamp, refit_days: int = REFIT_DAYS, origin: pd.Timestamp = ANCHOR_ORIGIN) -> int:
    """The position of the grid anchor at or before ``anchor`` on the refit grid (``origin`` is 0)."""
    o = origin.tz_convert(NY).tz_localize(None)
    a = anchor.tz_convert(NY).tz_localize(None)
    return int(np.floor((a - o) / pd.Timedelta(days=refit_days)))


def grid_anchor(index: int, refit_days: int = REFIT_DAYS, origin: pd.Timestamp = ANCHOR_ORIGIN) -> pd.Timestamp:
    """The grid anchor at ``index`` (UTC), midnight New York."""
    naive = origin.tz_convert(NY).tz_localize(None) + index * pd.Timedelta(days=refit_days)
    return naive.tz_localize(NY).tz_convert("UTC")


def train_start(anchor: pd.Timestamp, months: int = TRAIN_MONTHS) -> pd.Timestamp:
    """First instant of the training window (the study subtracts calendar months from the UTC anchor)."""
    return anchor - pd.DateOffset(months=months)


def closure_windows(closures: pd.DataFrame | None) -> np.ndarray:
    """The [start, end) closure windows as UTC nanoseconds, shape (n, 2), sorted, with overlapping or touching windows
    merged into one (a minute is closed once, however many windows list it)."""
    if closures is None or len(closures) == 0:
        return np.empty((0, 2), dtype=np.int64)
    missing = [c for c in ("start", "end") if c not in closures.columns]
    if missing:
        raise ValueError(f"closure windows lack {missing}")
    start, end = pd.DatetimeIndex(closures["start"]), pd.DatetimeIndex(closures["end"])
    if start.tz is None or end.tz is None:
        raise ClockError("closure windows must be timezone-aware")
    out = np.c_[start.tz_convert("UTC").as_unit("ns").asi8, end.tz_convert("UTC").as_unit("ns").asi8]
    if (out[:, 1] <= out[:, 0]).any():
        raise ValueError("every closure window must end after it starts")
    out = out[np.argsort(out[:, 0], kind="stable")]
    merged = [out[0].copy()]
    for w0, w1 in out[1:]:
        if w0 <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], w1)
        else:
            merged.append(np.array([w0, w1]))
    return np.array(merged, dtype=np.int64)


def _open_time(hours: pd.DatetimeIndex | np.ndarray, windows: np.ndarray) -> np.ndarray:
    """Nanoseconds of each hour [t, t + 1 h) outside the closure windows (merged, see ``closure_windows``)."""
    t0 = hours.as_unit("ns").asi8 if isinstance(hours, pd.DatetimeIndex) else np.asarray(hours, dtype=np.int64)
    t1 = t0 + HOUR.value
    closed = np.zeros(len(hours), dtype=np.int64)
    if len(hours):
        for w0, w1 in windows[(windows[:, 1] > t0[0]) & (windows[:, 0] < t1[-1])]:
            closed += np.clip(np.minimum(t1, w1) - np.maximum(t0, w0), 0, None)
    return HOUR.value - np.minimum(closed, HOUR.value)


def _schedule(instrument: Instrument, start: pd.Timestamp, end: pd.Timestamp,
              closures: pd.DataFrame | None) -> tuple[np.ndarray, ClockFields]:
    """``schedule_grid`` as UTC nanoseconds, with the bars' clock fields."""
    t0, t1 = start.tz_convert("UTC").as_unit("ns").value, end.tz_convert("UTC").as_unit("ns").value
    hours = np.arange(-(-t0 // HOUR.value) * HOUR.value, t1 + 1, HOUR.value, dtype=np.int64)
    f = HOUR_CLOCK.fields(hours)
    keep = kept_of(f, instrument)
    if not instrument.is_crypto:
        keep &= f.weekday < 5
    windows = closure_windows(closures)
    if len(windows):
        keep &= _open_time(hours, windows) >= MIN_OPEN.value
    at = np.flatnonzero(keep)
    return hours[at], f.take(at)


def schedule_grid(instrument: Instrument, start: pd.Timestamp, end: pd.Timestamp,
                  closures: pd.DataFrame | None = None) -> pd.DatetimeIndex:
    """The instrument's scheduled hourly bars (bar opens, UTC) in [start, end]: kept slots on trading days (Monday to
    Friday trading days on non-crypto), less the hours ``closures`` leave with under 50 open minutes."""
    return _utc_index(_schedule(instrument, start, end, closures)[0])


def _utc_index(stamps: np.ndarray) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(stamps.view("datetime64[ns]")).tz_localize("UTC")


class ScheduleGrid:
    """The scheduled bars from a week before ``start`` to two weeks past ``end`` (further, up to 180 days, until
    ``ahead`` bars lie past ``end``: a long closure moves the bars a forecast covers), with their clock fields.

    Sums over "the next h scheduled bars" add the h values directly, so a sum does not depend on how long the grid is:
    a live call over a few days and a walk-forward over months give the same numbers.
    """

    def __init__(self, instrument: Instrument, start: pd.Timestamp, end: pd.Timestamp,
                 closures: pd.DataFrame | None = None, ahead: int = 0):
        lookahead = LOOKAHEAD
        end_ns = end.tz_convert("UTC").as_unit("ns").value
        ns, fields = _schedule(instrument, start - LOOKBACK, end + lookahead, closures)
        while len(ns) - np.searchsorted(ns, end_ns, side="right") < ahead and lookahead < MAX_LOOKAHEAD:
            lookahead = min(2 * lookahead, MAX_LOOKAHEAD)
            ns, fields = _schedule(instrument, start - LOOKBACK, end + lookahead, closures)
        self._ns = ns
        self.grid = _utc_index(ns)
        self.clock = clock_arrays_of(fields, ns)

    def _next(self, origins: pd.DatetimeIndex) -> np.ndarray:
        return np.searchsorted(self._ns, origins.as_unit("ns").asi8, side="right")

    def next_bar(self, origins: pd.DatetimeIndex) -> np.ndarray:
        """The scheduled bar after each origin, as UTC nanoseconds (the minimum int64 where the grid ends first)."""
        p = self._next(origins)
        out = np.full(len(origins), np.iinfo(np.int64).min)
        ok = p < len(self.grid)
        out[ok] = self._ns[p[ok]]
        return out

    def next_opens(self, origins: pd.DatetimeIndex, k: int) -> np.ndarray:
        """(n, k) opens (UTC nanoseconds) of the next k scheduled bars after each origin; the minimum int64 where the
        grid ends first."""
        p = self._next(origins)[:, None] + np.arange(k)
        out = np.full(p.shape, np.iinfo(np.int64).min)
        ok = p < len(self.grid)
        out[ok] = self._ns[p[ok]]
        return out

    def sum_within(self, values: np.ndarray, origins: pd.DatetimeIndex, span: pd.Timedelta) -> np.ndarray:
        """Σ values over the scheduled bars opening in (t, t + span] after each origin t (values aligned to ``grid``);
        NaN where the grid ends first or a value in the window is NaN. Each window is summed on its own, so a value
        outside it (NaN where a block leaves the profile unset) never reaches it."""
        p = self._next(origins)
        q = np.searchsorted(self._ns, (origins + span).as_unit("ns").asi8, side="right")
        out = np.full(len(origins), np.nan)
        ok = q < len(self._ns)
        filled = ok & (q > p)
        out[ok & (q == p)] = 0.0
        if filled.any():
            bounds = np.empty(2 * int(filled.sum()), dtype=np.int64)
            bounds[0::2], bounds[1::2] = p[filled], q[filled]
            out[filled] = np.add.reduceat(np.asarray(values, dtype=np.float64), bounds)[0::2]
        return out

    def sum_next(self, values: np.ndarray, origins: pd.DatetimeIndex, h: int) -> np.ndarray:
        """Σ values over the next h scheduled bars after each origin (values aligned to ``grid``); NaN where the grid
        ends first or a value is NaN."""
        p = self._next(origins)
        out = np.full(len(origins), np.nan)
        ok = p + h <= len(self.grid)
        if ok.any():
            out[ok] = values[p[ok, None] + np.arange(h)].sum(axis=1)
        return out
