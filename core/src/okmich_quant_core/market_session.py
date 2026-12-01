"""The universal market session definition: one trading day, one trading week and the centres' sessions, for every
asset class and every venue.

Everything here takes and returns UTC. A timezone-aware timestamp in any zone is the instant it names; a naive
timestamp is broker or system time and is read with ``utc_offset`` (hours ahead of UTC; 0 when not given, i.e. the
stamps are taken as UTC). The sessions themselves follow the clocks of their centres, daylight saving included, because
the market does: the 17:00 New York roll is 21:00 UTC in summer and 22:00 UTC in winter.

- **Trading day:** from 18:00 New York to 17:00 New York the next day, named by the date it ends on. The roll hour,
  17:00-18:00 New York, closes the day; non-crypto markets are closed or thin in it.
- **Trading week:** from Sunday 17:00 to Friday 17:00 New York for every non-crypto market (FX opens at 17:00, other
  CFDs with the 18:00 trading day). Crypto trades every hour.
- **Session buckets** on the New York clock: Asia 18-02, London 02-08, London/New York morning 08-12, New York
  afternoon 12-18.
- **Cash sessions** of the three centres, weekdays: Tokyo 09:00-15:00 (15:30 from 2024-11-05) with lunch 11:30-12:30,
  London 08:00-16:30, New York 09:30-16:00.
"""
from __future__ import annotations

import enum
from dataclasses import dataclass

import numpy as np
import pandas as pd

NEW_YORK = "America/New_York"
ROLL_HOUR = 17                                          # New York hour that closes the trading day
DAY_SHIFT = pd.Timedelta(hours=6)                       # 18:00 New York + 6 h = midnight of the trading day's date
WEEK_CLOSE = (4, 17)                                    # Friday 17:00 New York
WEEK_OPEN = (6, 17)                                     # Sunday 17:00 New York
TSE_CLOSE_CHANGE = pd.Timestamp("2024-11-05")           # the Tokyo cash close moved from 15:00 to 15:30
HOUR = pd.Timedelta(hours=1)


class SessionBucket(enum.StrEnum):
    """The New York clock bucket of an hour."""

    ASIA = "Asia 18-02"
    LONDON = "London 02-08"
    NY_AM = "London/NY 08-12"
    NY_PM = "NY pm 12-18"


class Centre(enum.StrEnum):
    TOKYO = "tokyo"
    LONDON = "london"
    NEW_YORK = "new_york"


@dataclass(frozen=True)
class CashSession:
    tz: str
    open_minute: int                                    # minutes after local midnight
    close_minute: int
    lunch: tuple[int, int] | None = None


CASH_SESSIONS: dict[Centre, CashSession] = {
    Centre.TOKYO: CashSession("Asia/Tokyo", 9 * 60, 15 * 60, (11 * 60 + 30, 12 * 60 + 30)),
    Centre.LONDON: CashSession("Europe/London", 8 * 60, 16 * 60 + 30),
    Centre.NEW_YORK: CashSession(NEW_YORK, 9 * 60 + 30, 16 * 60),
}


def to_utc(stamps: pd.DatetimeIndex | pd.Timestamp, utc_offset: float | None = None) -> pd.DatetimeIndex | pd.Timestamp:
    """UTC (nanoseconds) for timezone-aware stamps in any zone, or for naive broker/system stamps that run
    ``utc_offset`` hours ahead of UTC (None or 0: they are UTC). An offset with aware stamps is an error: they carry
    their own."""
    scalar = isinstance(stamps, pd.Timestamp)
    idx = pd.DatetimeIndex([stamps]) if scalar else pd.DatetimeIndex(stamps)
    if idx.tz is not None:
        if utc_offset:
            raise ValueError("timezone-aware stamps carry their own offset; pass utc_offset only with naive stamps")
        out = idx.tz_convert("UTC")
    else:
        out = (idx - pd.to_timedelta(float(utc_offset or 0.0), unit="h")).tz_localize("UTC")
    out = out.as_unit("ns")
    return out[0] if scalar else out


def _new_york(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    if index.tz is None:
        raise ValueError("pass UTC (or other timezone-aware) stamps; convert broker time with to_utc first")
    return index.tz_convert(NEW_YORK)


def new_york_dst(index: pd.DatetimeIndex) -> np.ndarray:
    """True where New York is on daylight time (UTC-4)."""
    ny = _new_york(index).tz_localize(None).as_unit("ns").asi8
    utc = index.tz_convert("UTC").tz_localize(None).as_unit("ns").asi8
    return ny - utc == -4 * HOUR.value


def new_york_hour(index: pd.DatetimeIndex) -> np.ndarray:
    return _new_york(index).hour.to_numpy()


def trading_day(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """The trading day (a naive date at midnight) each instant belongs to: 18:00 New York starts the next day's."""
    return (_new_york(index).tz_localize(None) + DAY_SHIFT).normalize()


def is_roll_hour(index: pd.DatetimeIndex) -> np.ndarray:
    """True for the roll hour, 17:00-18:00 New York."""
    return new_york_hour(index) == ROLL_HOUR


def in_weekend(index: pd.DatetimeIndex) -> np.ndarray:
    """True for instants in the weekend close of non-crypto markets: Friday 17:00 to Sunday 17:00 New York."""
    ny = _new_york(index)
    dow, hour = ny.dayofweek.to_numpy(), ny.hour.to_numpy()
    return ((dow == WEEK_CLOSE[0]) & (hour >= WEEK_CLOSE[1])) | (dow == 5) | ((dow == WEEK_OPEN[0]) & (hour < WEEK_OPEN[1]))


def session_bucket(index: pd.DatetimeIndex) -> np.ndarray:
    """The ``SessionBucket`` value of each instant."""
    return bucket_of_new_york_hour(new_york_hour(index))


def bucket_of_new_york_hour(ny_hour: np.ndarray) -> np.ndarray:
    out = np.full(len(ny_hour), SessionBucket.ASIA.value, dtype=object)
    out[(ny_hour >= 2) & (ny_hour < 8)] = SessionBucket.LONDON.value
    out[(ny_hour >= 8) & (ny_hour < 12)] = SessionBucket.NY_AM.value
    out[(ny_hour >= 12) & (ny_hour < 18)] = SessionBucket.NY_PM.value
    return out


def cash_open_fraction(index: pd.DatetimeIndex, centre: Centre) -> np.ndarray:
    """Share of each hour [t, t + 1 h) inside the centre's cash session (weekdays only; Tokyo's lunch excluded)."""
    s = CASH_SESSIONS[Centre(centre)]
    if index.tz is None:
        raise ValueError("pass UTC (or other timezone-aware) stamps; convert broker time with to_utc first")
    local = index.tz_convert(s.tz)
    m0 = (local.hour * 60 + local.minute).to_numpy().astype(float)
    weekday = local.dayofweek.to_numpy() < 5
    close = np.full(len(index), float(s.close_minute))
    if centre == Centre.TOKYO:
        close = np.where(local.tz_localize(None) >= TSE_CLOSE_CHANGE, 15 * 60 + 30.0, close)
    overlap = np.clip(np.minimum(m0 + 60, close) - np.maximum(m0, s.open_minute), 0, 60)
    if s.lunch is not None:
        overlap -= np.clip(np.minimum(m0 + 60, s.lunch[1]) - np.maximum(m0, s.lunch[0]), 0, 60)
    return np.where(weekday, overlap / 60.0, 0.0)


def weekend_offset_hint(index: pd.DatetimeIndex, max_hours: float = 12.0) -> float | None:
    """The shift (hours, in half hours) that would move the most stamps out of the weekend close, if any shift does
    better than none: a hint for a wrong ``utc_offset``."""
    base = int(in_weekend(index).sum())
    best, best_n = None, base
    for k in np.arange(-max_hours, max_hours + 0.5, 0.5):
        if k == 0:
            continue
        n = int(in_weekend(index - pd.to_timedelta(k, unit="h")).sum())
        if n < best_n:
            best, best_n = float(k), n
    return best
