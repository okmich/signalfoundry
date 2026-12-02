"""The clock of whole UTC hours, computed once per hour for the process.

Every clock field the toolkit reads (New York hour, daylight time, trading day, weekday, New York month and the cash
centres' session shares) is a function of the instant alone, so each hour is computed once, vectorised over the range
first asked for and extended as later calls ask for hours outside it. A live call then reads a few positions instead of
running the timezone arithmetic per symbol. Instants that are not whole hours are computed directly.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass

import numpy as np
import pandas as pd

from okmich_quant_core.market_session import (Centre, cash_open_fraction, new_york_dst, new_york_hour,
                                              trading_day)

HOUR_NS = 3_600_000_000_000
NEW_YORK = "America/New_York"
CENTRES = tuple(Centre)
_CHUNK_HOURS = 24 * 64                      # extend the range in whole chunks so neighbouring calls reuse it


@dataclass(frozen=True)
class ClockFields:
    """Clock fields of a set of instants, aligned to them."""

    ny_hour: np.ndarray
    dst: np.ndarray
    day: np.ndarray                         # trading-day dates, datetime64[ns]
    weekday: np.ndarray                     # of the trading day
    ny_month: np.ndarray                    # New York calendar month, as a monthly period ordinal
    open_share: dict[Centre, np.ndarray]

    def take(self, positions: np.ndarray) -> "ClockFields":
        return ClockFields(self.ny_hour[positions], self.dst[positions], self.day[positions],
                           self.weekday[positions], self.ny_month[positions],
                           {c: v[positions] for c, v in self.open_share.items()})


def compute_fields(stamps: np.ndarray) -> ClockFields:
    """The clock fields of UTC-nanosecond instants, computed directly."""
    idx = pd.DatetimeIndex(np.asarray(stamps, dtype=np.int64)).tz_localize("UTC")
    day = trading_day(idx)
    month = idx.tz_convert(NEW_YORK).tz_localize(None).to_period("M").asi8
    return ClockFields(new_york_hour(idx), new_york_dst(idx), day.to_numpy(), day.dayofweek.to_numpy(),
                       np.asarray(month, dtype=np.int64), {c: cash_open_fraction(idx, c) for c in CENTRES})


class _HourClock:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._table: tuple[int, ClockFields] | None = None          # (first hour, fields of consecutive hours)

    def _extend(self, lo: int, hi: int) -> tuple[int, ClockFields]:
        with self._lock:
            table = self._table
            if table is not None and table[0] <= lo and hi < table[0] + len(table[1].ny_hour):
                return table
            first = lo if table is None else min(lo, table[0])
            last = hi if table is None else max(hi, table[0] + len(table[1].ny_hour) - 1)
            first -= first % _CHUNK_HOURS
            last += _CHUNK_HOURS - 1 - last % _CHUNK_HOURS
            if table is None:
                fields = compute_fields(np.arange(first, last + 1, dtype=np.int64) * HOUR_NS)
            else:
                old_first, old = table
                parts = []
                if first < old_first:
                    parts.append(compute_fields(np.arange(first, old_first, dtype=np.int64) * HOUR_NS))
                parts.append(old)
                old_last = old_first + len(old.ny_hour) - 1
                if last > old_last:
                    parts.append(compute_fields(np.arange(old_last + 1, last + 1, dtype=np.int64) * HOUR_NS))
                fields = ClockFields(*(np.concatenate([getattr(p, f) for p in parts])
                                       for f in ("ny_hour", "dst", "day", "weekday", "ny_month")),
                                     {c: np.concatenate([p.open_share[c] for p in parts]) for c in CENTRES})
            self._table = (first, fields)
            return self._table

    def fields(self, stamps: np.ndarray) -> ClockFields:
        """The clock fields of UTC-nanosecond instants (any order, repeats allowed)."""
        stamps = np.asarray(stamps, dtype=np.int64)
        if not len(stamps) or (stamps % HOUR_NS != 0).any():
            return compute_fields(stamps)
        hours = stamps // HOUR_NS
        first, table = self._extend(int(hours.min()), int(hours.max()))
        return table.take(hours - first)

    def hour_and_day(self, stamps: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(New York hour, trading day) of UTC-nanosecond instants: ``fields`` for the session keys alone."""
        stamps = np.asarray(stamps, dtype=np.int64)
        if not len(stamps) or (stamps % HOUR_NS != 0).any():
            f = compute_fields(stamps)
            return f.ny_hour, f.day
        hours = stamps // HOUR_NS
        first, table = self._extend(int(hours.min()), int(hours.max()))
        return table.ny_hour[hours - first], table.day[hours - first]


HOUR_CLOCK = _HourClock()


def clock_fields_of(index: pd.DatetimeIndex) -> ClockFields:
    """``HOUR_CLOCK`` fields of a timezone-aware index."""
    if index.tz is None:
        raise ValueError("pass UTC (or other timezone-aware) stamps; convert broker time with to_utc first")
    return HOUR_CLOCK.fields(index.tz_convert("UTC").as_unit("ns").asi8)
