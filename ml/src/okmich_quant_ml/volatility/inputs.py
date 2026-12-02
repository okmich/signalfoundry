"""B3: the 42 inputs of the ridge forecasters, in a fixed column order (``B3_COLUMNS``).

- B1 (3): the F1 inputs, HAR on RV* = RV / S.
- Session calendar (22), about the next bar: its New York session bucket, the share of the next bar and the next four
  inside the Tokyo, London and New York cash sessions, hour sin/cos, weekday dummies, and NYSE, English and Japanese
  holiday flags for its trading day.
- Session state (3): ln mean RV* so far in the current session, in the previous session and in the same session the
  trading day before the next bar's. A session instance is a run of consecutive bars sharing (trading day, bucket).
- Extended (14): semivariances, jump share and HARQ (some with their day means), Parkinson*, release
  counts in the next 1, 4 and day bars, a major release in the next day, and the cross-asset factor (mean ln RV* of the
  factor basket at the same UTC hour, own symbol left out) with its day mean.

Every input at row t uses rows <= t, except facts about the next bars, which are known in advance: their opens, clock,
holidays and scheduled releases. Which bars are next is the caller's ``nxt`` matrix: the next kept rows of the panel
(``next_rows``, also the training rows' convention in both modes) or the trading schedule
(``ScheduleGrid.next_opens``: live).
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd

from okmich_quant_core.market_session import Centre, SessionBucket
from okmich_quant_ml.volatility.calendar import HolidayCentre, HolidayDates, ReleaseCalendar
from okmich_quant_ml.volatility.clock import HOUR_CLOCK
from okmich_quant_ml.volatility.forecasters import (HAR_COLUMNS, MIN_TRAIN_WEEKS, RIDGE_HORIZONS, RidgePrep,
                                                    forward_sum, har_features, split_at, trailing_mean)
from okmich_quant_ml.volatility.instruments import AssetClass, Instrument
from okmich_quant_ml.volatility.profile import SeasonalProfile
from okmich_quant_ml.volatility.schedule import HOUR, train_start

NO_BAR = np.iinfo(np.int64).min
HOUR_NS = 3_600_000_000_000
CROSS_FLOOR = 1e-6
CROSS_SPAN = pd.Timedelta(days=3)                 # basket history read before the first row, for the factor's day mean
CENTRES = (Centre.TOKYO, Centre.LONDON, Centre.NEW_YORK)
NEXT_BUCKETS = (SessionBucket.LONDON, SessionBucket.NY_AM, SessionBucket.NY_PM)   # Asia is the base

SESSION_CALENDAR_COLUMNS = (
    ("next_is_london", "next_is_ny_am", "next_is_ny_pm")
    + tuple(f"open_{c}_next{k}" for c in CENTRES for k in (1, 4))
    + ("hour_sin1", "hour_cos1", "hour_sin2", "hour_cos2")
    + tuple(f"weekday_{d}" for d in range(1, 7))
    + tuple(f"holiday_{c}" for c in HolidayCentre))
SESSION_STATE_COLUMNS = ("sess_so_far", "sess_prev", "sess_yesterday")
EXTENDED_COLUMNS = ("ln_rs_neg", "ln_rs_pos", "ln_rs_neg_day", "jump_share", "jump_share_day", "harq_q", "harq_q_x_h",
                    "ln_parkinson", "events_next1", "events_next4", "events_next_day", "major_next_day", "cross_now",
                    "cross_day")
B3_COLUMNS = HAR_COLUMNS + SESSION_CALENDAR_COLUMNS + SESSION_STATE_COLUMNS + EXTENDED_COLUMNS
CLASS_COLUMNS = tuple(f"class_{c}" for c in AssetClass if c is not AssetClass.CRYPTO)   # crypto is the base
B3_INPUTS = ("rv", "rs_neg", "rs_pos", "bpv", "rq", "parkinson", "ny_hour", "day")


def next_rows(index: pd.DatetimeIndex, k: int) -> np.ndarray:
    """(n, k) opens (UTC nanoseconds) of the next k rows after each row; ``NO_BAR`` past the end."""
    stamps = index.as_unit("ns").asi8
    out = np.full((len(stamps), k), NO_BAR, dtype=np.int64)
    for j in range(min(k, max(len(stamps) - 1, 0))):
        out[:len(stamps) - 1 - j, j] = stamps[1 + j:]
    return out


def class_dummies(instrument: Instrument, n: int) -> np.ndarray:
    """(n, 3) asset-class dummies in ``CLASS_COLUMNS`` order (the pooled fit's extra inputs)."""
    out = np.zeros((n, len(CLASS_COLUMNS)))
    if instrument.asset_class is not AssetClass.CRYPTO:
        out[:, list(AssetClass).index(instrument.asset_class) - 1] = 1.0
    return out


def _utc(stamps: np.ndarray) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(stamps).tz_localize("UTC")


def _counts(stamps: np.ndarray, starts: np.ndarray, ends: np.ndarray, ok: np.ndarray) -> np.ndarray:
    out = np.full(len(starts), np.nan)
    out[ok] = np.searchsorted(stamps, ends[ok], side="left") - np.searchsorted(stamps, starts[ok], side="left")
    return out


def _bucket_code(ny_hour: np.ndarray) -> np.ndarray:
    """The ``SessionBucket`` of each New York hour as its position in the enum (Asia 0, London 1, NY am 2, NY pm 3),
    which is also its order inside a trading day."""
    h = np.asarray(ny_hour)
    return np.select([(h >= 2) & (h < 8), (h >= 8) & (h < 12), (h >= 12) & (h < 18)], [1, 2, 3], 0)


def _day_number(days) -> np.ndarray:
    return np.asarray(days, dtype="datetime64[D]").astype(np.int64)


@dataclass(frozen=True)
class _Clock:
    """The clock of a set of bar opens, computed once per distinct open: New York hour, trading day and the cash
    session shares."""

    stamps: np.ndarray               # sorted distinct opens, UTC ns
    hour: np.ndarray
    day: np.ndarray                  # trading-day dates, datetime64[ns]
    open_share: dict[Centre, np.ndarray]

    @classmethod
    def of(cls, opens: np.ndarray) -> "_Clock":
        stamps = np.unique(opens[opens != NO_BAR])
        f = HOUR_CLOCK.fields(stamps)
        return cls(stamps, f.ny_hour, f.day, {c: f.open_share[c] for c in CENTRES})

    def at(self, opens: np.ndarray) -> np.ndarray:
        """Positions of ``opens`` (all present) in ``stamps``."""
        return np.searchsorted(self.stamps, opens)


def session_calendar(nxt: np.ndarray, holidays: HolidayDates, clock: _Clock | None = None) -> np.ndarray:
    """The 22 session-calendar inputs (``SESSION_CALENDAR_COLUMNS``) from the next bars' opens ``nxt`` (n, >= 4)."""
    n = len(nxt)
    clock = clock or _Clock.of(nxt[:, :4])
    out = np.full((n, len(SESSION_CALENDAR_COLUMNS)), np.nan)
    ok1 = nxt[:, 0] != NO_BAR
    p1 = clock.at(nxt[ok1, 0])
    hour = np.full(n, np.nan)
    hour[ok1] = clock.hour[p1]
    code = _bucket_code(hour[ok1])
    col = 0
    for b in NEXT_BUCKETS:
        out[ok1, col] = (code == list(SessionBucket).index(b)).astype(float)
        col += 1
    ok4 = (nxt[:, :4] != NO_BAR).all(axis=1)
    p4 = clock.at(nxt[ok4, :4].ravel())
    for c in CENTRES:
        share = clock.open_share[c]
        out[ok1, col] = share[p1]
        out[ok4, col + 1] = share[p4].reshape(-1, 4).mean(axis=1)
        col += 2
    for k in (1, 2):
        out[:, col] = np.sin(2 * np.pi * k * hour / 24.0)
        out[:, col + 1] = np.cos(2 * np.pi * k * hour / 24.0)
        col += 2
    days = np.full(n, np.datetime64("NaT"), dtype="datetime64[ns]")
    days[ok1] = clock.day[p1]
    weekday = np.full(n, np.nan)
    weekday[ok1] = (days[ok1].astype("datetime64[D]").astype(np.int64) + 3) % 7    # 1970-01-01 was a Thursday
    for d in range(1, 7):
        out[ok1, col] = (weekday[ok1] == d).astype(float)
        col += 1
    uniq, back = np.unique(days, return_inverse=True)
    out[:, col:col + len(HolidayCentre)] = holidays.flags(uniq)[back]
    return out


def _run_means(v: np.ndarray, k_in: np.ndarray, last_row: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per row, the mean of its run so far (NaN on a NaN row), and per run, the mean of its non-NaN values; a run is a
    stretch of consecutive rows (``k_in``: each row's position in its run, ``last_row``: each run's last row). The sums
    are Kahan-compensated in row order, as pandas' grouped cumsum and mean compute them, so the results are the same to
    the bit."""
    valid = np.isfinite(v)
    x = np.where(valid, v, 0.0)
    acc, comp, count = x.copy(), np.zeros(len(v)), valid.astype(np.int64)
    for k in range(1, int(k_in.max()) + 1):             # runs are session cells: a few rows each
        r = np.flatnonzero(k_in == k)
        y = x[r] - comp[r - 1]
        t = acc[r - 1] + y
        comp[r] = np.where(valid[r], (t - acc[r - 1]) - y, comp[r - 1])
        acc[r] = np.where(valid[r], t, acc[r - 1])
        count[r] = count[r - 1] + valid[r]
    so_far = np.where(valid, acc / (k_in + 1), np.nan)
    n_last = count[last_row]
    return so_far, np.where(n_last > 0, acc[last_row] / np.maximum(n_last, 1), np.nan)


def session_state(ny_hour: np.ndarray, day: np.ndarray, values: np.ndarray, nxt_first: np.ndarray,
                  floor: float, clock: _Clock | None = None) -> np.ndarray:
    """(n, 3): ln mean of ``values`` over the current session so far, the previous session and the same session the
    trading day before the next bar's, each floored. "Previous" is relative to the next bar: the session holding t when
    the next bar starts a new one, else the one before it. Every mean reads rows <= t only."""
    n = len(values)
    if not n:
        return np.zeros((0, 3))
    day_num = _day_number(day)
    missing_day = day_num == np.iinfo(np.int64).min                      # NaT: the row reads as a missing value
    if missing_day.any():
        values = np.where(missing_day, np.nan, np.asarray(values, dtype=np.float64))
    key = day_num * 4 + _bucket_code(ny_hour)          # (trading day, bucket), increasing through time
    starts = np.r_[True, key[1:] != key[:-1]]
    instance = np.cumsum(starts) - 1
    first_row = np.flatnonzero(starts)
    last_row = np.r_[first_row[1:] - 1, n - 1]
    so_far, inst_mean = _run_means(np.asarray(values, dtype=np.float64), np.arange(n) - first_row[instance], last_row)
    inst_key = key[first_row]
    ok = nxt_first != NO_BAR
    clock = clock or _Clock.of(nxt_first)
    pos = clock.at(nxt_first[ok])
    nxt_day = np.full(n, -1, dtype=np.int64)
    nxt_day[ok] = _day_number(clock.day[pos])
    nxt_code = np.zeros(n, dtype=np.int64)
    nxt_code[ok] = _bucket_code(clock.hour[pos])
    nxt_key = nxt_day * 4 + nxt_code
    same = ok & (nxt_key == key)
    prev = np.full(n, np.nan)
    before = same & (instance > 0)
    prev[before] = inst_mean[instance[before] - 1]
    prev[ok & ~same] = so_far[ok & ~same]
    # the same session the trading day before the next bar's: rows <= t only (a cell is a contiguous run of rows)
    new_day = np.r_[True, day_num[1:] != day_num[:-1]]
    day_id = np.cumsum(new_day) - 1
    prev_distinct = np.where(day_id > 0, day_num[new_day][np.maximum(day_id - 1, 0)], -1)
    target_day = np.where(nxt_day > day_num, day_num, prev_distinct)
    target_key = target_day * 4 + nxt_code
    c = np.minimum(np.searchsorted(inst_key, target_key), max(len(inst_key) - 1, 0))
    rows = np.arange(n)
    found = ok & (target_day >= 0) & (inst_key[c] == target_key) & (first_row[c] <= rows)
    yesterday = np.full(n, np.nan)
    yesterday[found] = so_far[np.minimum(rows[found], last_row[c[found]])]
    return np.log(np.maximum(np.c_[so_far, prev, yesterday], floor))


def extended(work: pd.DataFrame, s: np.ndarray, instrument: Instrument, floor_star: float, har_h_star: np.ndarray,
             nxt: np.ndarray, releases: ReleaseCalendar, cross_now: np.ndarray, cross_day: np.ndarray) -> np.ndarray:
    """The 14 extended inputs (``EXTENDED_COLUMNS``)."""
    rv = work["rv"].to_numpy(dtype=np.float64)
    day = instrument.bars_per_day
    rs_neg = work["rs_neg"].to_numpy(dtype=np.float64) / s
    rs_pos = work["rs_pos"].to_numpy(dtype=np.float64) / s
    jump = np.clip(1.0 - work["bpv"].to_numpy(dtype=np.float64) / np.maximum(rv, 1e-20), 0.0, 1.0)
    rq = np.maximum(work["rq"].to_numpy(dtype=np.float64), 1e-30)
    q = np.clip(np.log(np.sqrt(rq) / np.maximum(rv, 1e-20)), -5, 5)
    starts = nxt[:, 0]
    counts = []
    for k in (1, 4, day):
        ok = (starts != NO_BAR) & (nxt[:, k - 1] != NO_BAR)
        counts.append(_counts(releases.stamps, starts, nxt[:, k - 1] + HOUR_NS, ok))
    ok_day = (starts != NO_BAR) & (nxt[:, day - 1] != NO_BAR)
    major = _counts(releases.major_stamps, starts, nxt[:, day - 1] + HOUR_NS, ok_day)
    major = np.where(np.isnan(major), np.nan, (major > 0).astype(float))
    return np.c_[np.log(np.maximum(rs_neg, floor_star / 2)), np.log(np.maximum(rs_pos, floor_star / 2)),
                 np.log(np.maximum(trailing_mean(rs_neg, day), floor_star / 2)), jump, trailing_mean(jump, day), q,
                 q * har_h_star, np.log(np.maximum(work["parkinson"].to_numpy(dtype=np.float64) / s, floor_star)),
                 counts[0], counts[1], counts[2], major, cross_now, cross_day]


def basket_star(panels: Mapping[str, pd.DataFrame], profiles: Mapping[str, SeasonalProfile], start: pd.Timestamp,
                end: pd.Timestamp, keep_rows: tuple[pd.Timestamp, int] | None = None) -> dict[str, pd.Series]:
    """RV* (RV over the symbol's own profile) of each basket symbol with a profile, on its rows in [start, end].
    ``keep_rows`` (t, k): each symbol also keeps its last k rows before t, however far back an outage pushes them, so a
    rolling mean over the basket's last day of hours before t is the full panel's."""
    out = {}
    for sym, profile in profiles.items():
        panel = panels.get(sym)
        if panel is None:
            continue
        lo, hi = panel.index.searchsorted(start), panel.index.searchsorted(end, side="right")
        if keep_rows is not None:
            lo = min(lo, max(int(panel.index.searchsorted(keep_rows[0])) - keep_rows[1], 0))
        rows = panel.iloc[lo:hi]
        if len(rows):
            out[sym] = pd.Series(rows["rv"].to_numpy(dtype=np.float64) / profile.expected(rows), index=rows.index)
    return out


@dataclass(frozen=True)
class CrossFactor:
    """The cross-asset factor on the hours any basket symbol (but the one left out) has a bar: the mean ln RV* now,
    and its rolling mean over a day of those hours."""

    stamps: np.ndarray               # sorted, UTC ns
    now: np.ndarray
    day: np.ndarray

    def at(self, index: pd.DatetimeIndex) -> tuple[np.ndarray, np.ndarray]:
        """The factor at the hours of ``index`` (NaN where no basket symbol has a bar)."""
        stamps = index.as_unit("ns").asi8
        pos = np.searchsorted(self.stamps, stamps)
        hit = pos < len(self.stamps)
        hit[hit] = self.stamps[pos[hit]] == stamps[hit]
        now, day = np.full(len(stamps), np.nan), np.full(len(stamps), np.nan)
        now[hit], day[hit] = self.now[pos[hit]], self.day[pos[hit]]
        return now, day


def cross_factor_series(own: str, star_by: Mapping[str, pd.Series], bars_per_day: int) -> CrossFactor:
    """The mean of ln max(RV*, 1e-6) over the basket symbols other than ``own`` at each UTC hour any of them has a bar,
    and its rolling mean over ``bars_per_day`` of those hours (at least half of them)."""
    others = [s for sym, s in star_by.items() if sym != own]
    if not others:
        empty = np.zeros(0)
        return CrossFactor(np.zeros(0, dtype=np.int64), empty, empty)
    stamps = np.unique(np.concatenate([s.index.as_unit("ns").asi8 for s in others]))
    total, count = np.zeros(len(stamps)), np.zeros(len(stamps))
    for s in others:
        v = np.log(np.maximum(s.to_numpy(dtype=np.float64), CROSS_FLOOR))
        pos = np.searchsorted(stamps, s.index.as_unit("ns").asi8)
        ok = ~np.isnan(v)
        total[pos[ok]] += v[ok]
        count[pos[ok]] += 1
    with np.errstate(invalid="ignore", divide="ignore"):
        now = total / count
    n, w, least = len(now), bars_per_day, bars_per_day // 2
    day = np.full(n, np.nan)
    if n >= w:
        day[w - 1:] = np.lib.stride_tricks.sliding_window_view(now, w).mean(axis=1)
    for i in range(max(least - 1, 0), min(w - 1, n)):                 # the first hours: a partial day
        day[i] = now[:i + 1].mean()
    return CrossFactor(stamps, now, day)


def cross_asset_factor(own: str, star_by: Mapping[str, pd.Series], index: pd.DatetimeIndex, bars_per_day: int,
                       factor: CrossFactor | None = None) -> tuple[np.ndarray, np.ndarray]:
    """``cross_factor_series`` at the hours of ``index`` (``factor``: that series, computed once for several
    symbols)."""
    return (factor if factor is not None else cross_factor_series(own, star_by, bars_per_day)).at(index)


def b3_matrix(work: pd.DataFrame, s: np.ndarray, floor_star: float, instrument: Instrument, nxt: np.ndarray,
              holidays: HolidayDates, releases: ReleaseCalendar, cross_now: np.ndarray,
              cross_day: np.ndarray, har: np.ndarray | None = None) -> np.ndarray:
    """(n, 42) B3 inputs (``B3_COLUMNS``) for every row of ``work`` (contiguous panel rows with ``B3_INPUTS``); ``s`` is
    each row's expected RV, ``nxt`` the next bars' opens (n, >= bars_per_day). Rows need a week of history before them
    for the HAR inputs. ``har``: ``har_features`` of these rows, when already made."""
    rv_star = work["rv"].to_numpy(dtype=np.float64) / s
    har = har_features(rv_star, instrument, floor_star) if har is None else har
    clock = _Clock.of(nxt[:, :4])
    cal = session_calendar(nxt, holidays, clock)
    state = session_state(work["ny_hour"].to_numpy(), work["day"].to_numpy(), rv_star, nxt[:, 0], floor_star, clock)
    ext = extended(work, s, instrument, floor_star, har[:, 0], nxt, releases, cross_now, cross_day)
    return np.c_[har, cal, state, ext]


@dataclass(frozen=True)
class RidgeRows:
    """One symbol's ridge training matrices at an anchor: B3 inputs and the three targets ln(V/S) on panel rows, with
    the fit and calibration row positions."""

    symbol: str
    instrument: Instrument
    x: np.ndarray                    # (n, 42)
    y: np.ndarray                    # (n, 3), RIDGE_HORIZONS
    fit: np.ndarray
    cal: np.ndarray


def ridge_rows(panel: pd.DataFrame, prep: RidgePrep, instrument: Instrument, anchor: pd.Timestamp, train_months: int,
               cutoff: pd.Timestamp, star_by: Mapping[str, pd.Series], holidays: HolidayDates,
               releases: ReleaseCalendar, cross: CrossFactor | None = None) -> RidgeRows | None:
    """The training rows of the bars closed by ``anchor`` in the ``train_months`` before it, on the
    symbol's fit-side preprocessing ``prep``: origins end one trading day before the anchor for every horizon; the fit
    rows are those whose targets have closed by ``cutoff``, the calibration rows those from it on. Inputs about the next
    bars use the next kept rows, the bars the targets sum. None with 4 weeks of training bars or fewer. ``cross``: the
    cross-asset factor's series (``cross_factor_series``, on the fit-side basket profiles), when shared."""
    idx = panel.index
    pos_a = int(idx.searchsorted(anchor - HOUR, side="right"))
    train_lo = int(idx.searchsorted(train_start(anchor, train_months)))
    week, day = instrument.bars_per_week, instrument.bars_per_day
    if pos_a - train_lo <= MIN_TRAIN_WEEKS * week:
        return None
    w0 = max(0, train_lo - week)
    work = panel.iloc[w0:pos_a]
    s = prep.profile.expected(work)
    now, day_mean = cross_asset_factor(instrument.name, star_by, work.index, day, cross)
    x = b3_matrix(work, s, prep.floor_star, instrument, next_rows(work.index, day), holidays, releases, now, day_mean)
    s_series = pd.Series(s, index=work.index)
    y = np.empty((len(work), len(RIDGE_HORIZONS)))
    for j, hz in enumerate(RIDGE_HORIZONS):
        h = hz.bars(instrument)
        y[:, j] = np.log(np.maximum(forward_sum(work["rv"], h).to_numpy() / forward_sum(s_series, h).to_numpy(),
                                    prep.floor_star))
    train = np.arange(train_lo - w0, len(work) - day)
    closed = np.arange(len(work)) + day < int(work.index.searchsorted(cutoff))     # the day-ahead target, the longest
    fit, cal = split_at(work.index, train, closed, cutoff)
    return RidgeRows(instrument.name, instrument, x, y, fit, cal)
