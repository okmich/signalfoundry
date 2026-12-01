"""The hourly panel: realised measures per UTC hour from intraday bars, the kept-hour rule and the market clock.

Input: OHLC bars of 5 minutes or finer (finer bars are aggregated to 5 minutes), with ``spread`` and ``volume`` when
the source has them. Timestamps are bar opens in the source's own time: timezone-aware in any zone, or naive broker
or system time with ``utc_offset`` (hours ahead of UTC; without it they are read as UTC). Sessions, the trading day
and the roll hour are ``okmich_quant_core.market_session``'s, the one definition every asset class shares.

Two checks catch stamps read with the wrong offset and raise ``ClockError``, naming the offset that fits:
- a non-crypto bar inside the weekend close (Friday 17:00 to Sunday 17:00 New York): stamps read late, on every
  market, or early on FX (it opens at 17:00 Sunday);
- index and metal bars filling the roll hour (17:00-18:00 New York, the CME daily break) on most trading days: stamps
  read early. FX trades through the roll hour, so it is not checked there.

Output, per kept hour (UTC): OHLC, median spread (NaN without spread), rv = Σr², the semivariances, bipower
variation, realised quarticity, Parkinson, Garman-Klass, n_sub, and the clock fields ny_hour, dst, day, weekday,
gap_hours, week_open and ret.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from okmich_quant_core.market_session import (DAY_SHIFT, NEW_YORK, in_weekend, is_roll_hour, new_york_dst,
                                              new_york_hour, to_utc, trading_day, weekend_offset_hint)
from okmich_quant_ml.volatility.errors import ClockError, PanelError
from okmich_quant_ml.volatility.instruments import AssetClass, Instrument

NY = NEW_YORK
MIN_SUB = 10                                       # of 12 five-minute bars
DAILY_BREAK_CLASSES = frozenset({AssetClass.INDEX, AssetClass.METAL})   # closed in the roll hour (CME daily break)
BREAK_BARS = 6                                     # 5-minute bars that make a roll hour "traded"
BREAK_SHARE = 0.5                                  # share of trading days with a traded roll hour that fails the check
BREAK_MIN_DAYS = 5
FIVE_MIN = pd.Timedelta(minutes=5)
PRICE_COLUMNS = ("open", "high", "low", "close")
SPREAD = "spread"

__all__ = ["DAY_SHIFT", "FIVE_MIN", "MIN_SUB", "NY", "apply_drops", "clock_arrays", "clock_fields", "five_minute_bars",
           "five_minute_returns", "hourly_measures", "hourly_panel", "hourly_panels", "kept_mask", "with_clock"]


def apply_drops(five: pd.DataFrame, drops: pd.DataFrame | None, utc_offset: float | None = None) -> pd.DataFrame:
    """Remove the bars inside each [start, end) window of ``drops`` (columns ``start``, ``end``; read like the bars:
    timezone-aware as they are, naive with ``utc_offset``)."""
    if drops is None or len(drops) == 0:
        return five
    starts = to_utc(pd.DatetimeIndex(drops["start"]), utc_offset).asi8
    ends = to_utc(pd.DatetimeIndex(drops["end"]), utc_offset).asi8
    stamps = five.index.asi8
    out = np.zeros(len(five), dtype=bool)
    for a, b in zip(starts, ends):
        out |= (stamps >= a) & (stamps < b)
    return five[~out]


def five_minute_bars(bars: pd.DataFrame, name: str) -> pd.DataFrame:
    """The bars on the 5-minute grid: 5-minute bars as they are, finer bars (a divisor of 5 minutes) aggregated
    (open first, high max, low min, close last, spread median). Coarser bars raise ``PanelError``: an hour's realised
    variance needs returns inside the hour."""
    if len(bars) < 2:
        return bars
    step = int(np.diff(bars.index.asi8).min())
    if step == FIVE_MIN.value:
        if (bars.index.asi8 % FIVE_MIN.value).any():
            raise ClockError(f"{name}: 5-minute bars must open on the 5-minute grid")
        return bars
    if step > FIVE_MIN.value or FIVE_MIN.value % step:
        raise PanelError(f"{name}: bars of {pd.Timedelta(step)} cannot build hourly realised variance; pass bars of "
                         "5 minutes or a divisor of 5 minutes")
    if (bars.index.asi8 % step).any():
        raise ClockError(f"{name}: {pd.Timedelta(step)} bars must open on their grid")
    agg = {"open": "first", "high": "max", "low": "min", "close": "last"}
    if SPREAD in bars.columns:
        agg[SPREAD] = "median"
    return bars.groupby(bars.index.floor("5min")).agg(agg)


def five_minute_returns(five: pd.DataFrame) -> np.ndarray:
    """Log return close-to-close when the previous bar is contiguous, else the bar's own open-to-close."""
    lc = np.log(five["close"].to_numpy(dtype=np.float64))
    lo = np.log(five["open"].to_numpy(dtype=np.float64))
    contiguous = np.r_[False, np.diff(five.index.asi8) == FIVE_MIN.value]
    return np.where(contiguous, lc - np.r_[np.nan, lc[:-1]], lc - lo)


def hourly_measures(five: pd.DataFrame) -> pd.DataFrame:
    """OHLC and realised measures per UTC hour from the 5-minute bars inside it (no row filtering)."""
    r = five_minute_returns(five)
    hour = five.index.floor("h")
    same_hour_prev = np.r_[False, hour[1:] == hour[:-1]]
    contiguous = np.r_[False, np.diff(five.index.asi8) == FIVE_MIN.value]
    abs_r = np.abs(r)
    lag_prod = np.where(same_hour_prev & contiguous, abs_r * np.r_[np.nan, abs_r[:-1]], np.nan)
    spread = five[SPREAD].to_numpy(dtype=np.float64) if SPREAD in five.columns else np.full(len(five), np.nan)
    frame = pd.DataFrame({"open": five["open"].to_numpy(), "high": five["high"].to_numpy(),
                          "low": five["low"].to_numpy(), "close": five["close"].to_numpy(),
                          "spread": spread, "sq": r ** 2,
                          "pos": np.where(r > 0, r ** 2, 0.0), "neg": np.where(r < 0, r ** 2, 0.0),
                          "quart": r ** 4, "lag_prod": lag_prod}, index=hour)
    g = frame.groupby(level=0)
    bars = g.agg(open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last"),
                 spread=("spread", "median"), rv=("sq", "sum"), rs_pos=("pos", "sum"), rs_neg=("neg", "sum"),
                 quart=("quart", "sum"), lag_sum=("lag_prod", "sum"), n_lag=("lag_prod", "count"),
                 n_sub=("close", "count"))
    n = bars["n_sub"].to_numpy(dtype=np.float64)
    # Bipower variation: (pi/2) * n * mean(|r_i||r_{i-1}|) over the within-hour contiguous pairs
    n_lag = bars["n_lag"].to_numpy(dtype=np.float64)
    bars["bpv"] = np.where(n_lag > 0, (np.pi / 2) * n * bars["lag_sum"].to_numpy() / np.maximum(n_lag, 1), np.nan)
    bars["rq"] = n / 3.0 * bars["quart"].to_numpy()
    hl = np.log(bars["high"].to_numpy() / bars["low"].to_numpy())
    co = np.log(bars["close"].to_numpy() / bars["open"].to_numpy())
    bars["parkinson"] = hl ** 2 / (4.0 * np.log(2.0))
    bars["garman_klass"] = 0.5 * hl ** 2 - (2.0 * np.log(2.0) - 1.0) * co ** 2
    bars.index = pd.DatetimeIndex(bars.index).as_unit("ns")
    return bars.drop(columns=["quart", "lag_sum", "n_lag"])


def clock_arrays(index: pd.DatetimeIndex) -> dict[str, np.ndarray]:
    """ny_hour, dst, day (trading-day date), weekday, gap_hours and week_open for a sorted UTC index of kept bars."""
    day = trading_day(index)
    gap = np.full(len(index), np.nan)
    gap[1:] = np.diff(index.as_unit("ns").asi8) / 3.6e12
    return {"ny_hour": new_york_hour(index), "dst": new_york_dst(index), "day": day.to_numpy(),
            "weekday": day.dayofweek.to_numpy(), "gap_hours": gap, "week_open": np.nan_to_num(gap, nan=1e9) > 24.0}


def clock_fields(index: pd.DatetimeIndex) -> pd.DataFrame:
    """``clock_arrays`` as a frame on ``index``."""
    return pd.DataFrame(clock_arrays(index), index=index)


def kept_mask(index: pd.DatetimeIndex, instrument: Instrument) -> np.ndarray:
    """The calendar part of the kept-hour rule: not the roll hour (non-crypto), not a masked slot, not a closed day."""
    keep = np.ones(len(index), dtype=bool)
    if not instrument.is_crypto:
        keep &= ~is_roll_hour(index)
    if instrument.masked_slots:
        dst, ny_hour = new_york_dst(index), new_york_hour(index)
        keep &= ~np.array([(bool(d), int(h)) in instrument.masked_slots for d, h in zip(dst, ny_hour)])
    if instrument.closed_days:
        keep &= ~trading_day(index).isin(pd.DatetimeIndex(sorted(instrument.closed_days)))
    return keep


def with_clock(bars: pd.DataFrame, instrument: Instrument) -> pd.DataFrame:
    """Drop the roll hour, masked slots, closed days and thin hours, then add the clock fields and ret."""
    keep = kept_mask(bars.index, instrument) & (bars["n_sub"].to_numpy() >= MIN_SUB)
    if not keep.any():
        raise PanelError(f"{instrument.name}: no hour has {MIN_SUB} valid 5-minute bars outside the dropped slots")
    out = bars[keep].copy()
    clock = clock_fields(out.index)
    for col in clock.columns:
        out[col] = clock[col].to_numpy()
    lc = np.log(out["close"].to_numpy(dtype=np.float64))
    out["ret"] = np.r_[np.nan, np.diff(lc)]
    return out


DST_NOTE = "a server on New York time moves its UTC offset at each daylight-saving switch"


def _fix(shift: float | None, utc_offset: float | None, aware: bool) -> str:
    if not shift:
        return ""
    if aware:
        return f"; the stamps run {shift:+g} h off their timezone label"
    return f"; utc_offset={float(utc_offset or 0.0) + shift:g} fits"


def _check_weekend(five: pd.DataFrame, instrument: Instrument, utc_offset: float | None, aware: bool) -> None:
    if instrument.is_crypto:
        return
    hit = in_weekend(five.index)
    if hit.any():
        fix = _fix(weekend_offset_hint(five.index), utc_offset, aware)
        raise ClockError(f"{instrument.name}: {int(hit.sum())} bars fall in the weekend close, the first at "
                         f"{five.index[hit][0]}: the stamps are read with the wrong offset{fix} ({DST_NOTE}; bars of "
                         "a known bad window go in drops)")


def _roll_hour_traded(index: pd.DatetimeIndex) -> float:
    """Share of trading days whose roll hour holds at least ``BREAK_BARS`` bars."""
    days = trading_day(index)
    n_days = len(np.unique(days[days.dayofweek < 5]))
    roll = index[is_roll_hour(index)]
    if n_days == 0 or len(roll) == 0:
        return 0.0
    counts = pd.Series(1, index=roll.floor("h")).groupby(level=0).sum()
    return float((counts >= BREAK_BARS).sum()) / n_days


def _check_daily_break(five: pd.DataFrame, instrument: Instrument, utc_offset: float | None, aware: bool) -> None:
    if instrument.asset_class not in DAILY_BREAK_CLASSES:
        return
    days = trading_day(five.index)
    if len(np.unique(days[days.dayofweek < 5])) < BREAK_MIN_DAYS:
        return
    share = _roll_hour_traded(five.index)
    if share <= BREAK_SHARE:
        return
    shifts = np.arange(-6.0, 6.5, 0.5)
    best = min(shifts, key=lambda k: _roll_hour_traded(five.index - pd.to_timedelta(k, unit="h")))
    fix = _fix(float(best), utc_offset, aware)
    raise ClockError(f"{instrument.name}: the roll hour (17:00-18:00 New York, the daily break) trades on {share:.0%} "
                     f"of trading days: the stamps are read with the wrong offset{fix} ({DST_NOTE})")


def hourly_panel(bars: pd.DataFrame, instrument: Instrument, drops: pd.DataFrame | None = None,
                 utc_offset: float | None = None) -> pd.DataFrame:
    """The kept hourly bars of one symbol with realised measures and clock fields.

    ``bars``: OHLC (``spread`` and ``volume`` optional) of 5 minutes or finer, indexed by the bar open; naive stamps
    are read with ``utc_offset`` (hours ahead of UTC), else as UTC. ``drops``: optional [start, end) windows (columns
    ``start``, ``end``, read like the stamps) of corrupt or spliced data, removed before the hours are formed, so an
    hour left with fewer than 10 bars is dropped like a thin hour. Bars with a non-finite or non-positive close are
    invalid values and are removed; prices are never edited. Raises ``PanelError`` when no hour is kept and
    ``ClockError`` when the stamps are not sorted and unique or are read with the wrong offset (module docstring).
    """
    missing = [c for c in PRICE_COLUMNS if c not in bars.columns]
    if missing:
        raise PanelError(f"{instrument.name}: bars lack {missing}")
    if not isinstance(bars.index, pd.DatetimeIndex):
        raise ClockError(f"{instrument.name}: bars need a DatetimeIndex of bar opens")
    cols = list(PRICE_COLUMNS) + ([SPREAD] if SPREAD in bars.columns else [])
    aware = bars.index.tz is not None
    frame = bars.loc[:, cols].set_axis(to_utc(bars.index, utc_offset))
    if not frame.index.is_monotonic_increasing or frame.index.has_duplicates:
        raise ClockError(f"{instrument.name}: the bar stamps must be sorted and unique")
    five = five_minute_bars(apply_drops(frame, drops, utc_offset), instrument.name)
    close = five["close"].to_numpy(dtype=np.float64)
    five = five[np.isfinite(close) & (close > 0)]
    if five.empty:
        raise PanelError(f"{instrument.name}: no valid bars")
    _check_weekend(five, instrument, utc_offset, aware)
    _check_daily_break(five, instrument, utc_offset, aware)
    return with_clock(hourly_measures(five), instrument)


def hourly_panels(bars: dict[str, pd.DataFrame], instruments: dict[str, Instrument],
                  drops: dict[str, pd.DataFrame] | None = None, utc_offset: float | None = None) -> dict[str, pd.DataFrame]:
    """``hourly_panel`` for every symbol of ``bars``, all stamped with the same ``utc_offset``."""
    drops = drops or {}
    return {s: hourly_panel(f, instruments[s], drops.get(s), utc_offset) for s, f in bars.items()}
