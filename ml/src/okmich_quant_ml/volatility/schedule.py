"""Time structure: the refit grid, the training window and which bars count as "next".

Refit anchors sit every 28 days at Monday 00:00 New York on the study's grid (2025-03-03 + 28k days), so promoted
forecasts match the study's. A refit trains on the 12 months before its anchor.

Next bars (spec §2.6): every input about "the next h bars" (the profile sum S_{t,h} and the calendar inputs) uses the
instrument's trading schedule under ``NextBars.SCHEDULE``: every hour except the roll hour and masked slots, Sunday
18:00 → Friday 17:00 New York on non-crypto, every hour on crypto. That is known at the decision time. The study used
the next kept rows of the panel, which also skip unscheduled thin, dropped or holiday-closed hours;
``NextBars.PANEL`` reproduces it for parity with the study and is accepted by ``walk_forward`` only.
"""
from __future__ import annotations

import enum

import numpy as np
import pandas as pd

from okmich_quant_ml.volatility.instruments import Instrument
from okmich_quant_ml.volatility.panel import DAY_SHIFT, NY, clock_fields, kept_mask

ANCHOR_ORIGIN = pd.Timestamp("2025-03-03 00:00", tz=NY)
REFIT_DAYS = 28
TRAIN_MONTHS = 12
HOUR = pd.Timedelta(hours=1)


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


def train_start(anchor: pd.Timestamp, months: int = TRAIN_MONTHS) -> pd.Timestamp:
    """First instant of the training window (the study subtracts calendar months from the UTC anchor)."""
    return anchor - pd.DateOffset(months=months)


def schedule_grid(instrument: Instrument, start: pd.Timestamp, end: pd.Timestamp) -> pd.DatetimeIndex:
    """The instrument's scheduled hourly bars (bar opens, UTC) in [start, end]: kept slots on trading days (Monday to
    Friday trading days on non-crypto). Venue holiday closures are not modelled yet (see the promotion spec §2.6)."""
    hours = pd.date_range(start.tz_convert("UTC").ceil("h"), end.tz_convert("UTC"), freq="h")
    keep = kept_mask(hours, instrument)
    day = (hours.tz_convert(NY).tz_localize(None) + DAY_SHIFT).normalize()
    if not instrument.is_crypto:
        keep &= day.dayofweek < 5
    return hours[keep]


class ScheduledProfileSum:
    """S_{t,h} over the next h scheduled bars, for any origin t in the grid's span."""

    def __init__(self, instrument: Instrument, expected, start: pd.Timestamp, end: pd.Timestamp):
        grid = schedule_grid(instrument, start, end + pd.Timedelta(days=14))
        self.grid = grid
        self.cum = np.r_[0.0, np.cumsum(expected(clock_fields(grid)))]

    def sum_next(self, origins: pd.DatetimeIndex, h: int) -> np.ndarray:
        p = self.grid.searchsorted(origins, side="right")
        out = np.full(len(origins), np.nan)
        ok = p + h <= len(self.grid)
        out[ok] = self.cum[p[ok] + h] - self.cum[p[ok]]
        return out
