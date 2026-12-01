"""The hourly panel: realised measures per UTC hour from 5-minute bars, the kept-hour rule and the New York clock.

Input: 5-minute OHLC with spread, indexed by the bar open in UTC (the caller converts broker stamps first, e.g. with
``okmich_quant_utils.ohlc_audit``'s clock profiles). Output, per kept hour: OHLC, median spread, rv = Σr², the
semivariances, bipower variation, realised quarticity, Parkinson, n_sub, and the clock fields ny_hour, dst, day,
weekday, gap_hours, week_open and ret.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from okmich_quant_ml.volatility.errors import ClockError, PanelError
from okmich_quant_ml.volatility.instruments import ROLL_HOUR_NY, Instrument

NY = "America/New_York"
MIN_SUB = 10                                       # of 12 five-minute bars
DAY_SHIFT = pd.Timedelta(hours=6)                  # 18:00 New York + 6 h = midnight of the trading day's date
FIVE_MIN = pd.Timedelta(minutes=5)
FIVE_MIN_COLUMNS = ("open", "high", "low", "close", "spread")


def _check_utc(index: pd.Index, what: str) -> None:
    if not isinstance(index, pd.DatetimeIndex) or index.tz is None or str(index.tz) != "UTC":
        raise ClockError(f"{what}: the index must be a UTC DatetimeIndex")
    if not index.is_monotonic_increasing or index.has_duplicates:
        raise ClockError(f"{what}: the index must be sorted and unique")


def apply_drops(five: pd.DataFrame, drops: pd.DataFrame | None) -> pd.DataFrame:
    """Remove the 5-minute bars inside each [start, end) UTC window of ``drops`` (columns ``start``, ``end``)."""
    if drops is None or len(drops) == 0:
        return five
    stamps = five.index.asi8
    out = np.zeros(len(five), dtype=bool)
    for start, end in zip(pd.DatetimeIndex(drops["start"]), pd.DatetimeIndex(drops["end"])):
        if start.tz is None or end.tz is None:
            raise ClockError("drop windows must be timezone-aware")
        out |= (stamps >= start.tz_convert("UTC").value) & (stamps < end.tz_convert("UTC").value)
    return five[~out]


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
    frame = pd.DataFrame({"open": five["open"].to_numpy(), "high": five["high"].to_numpy(),
                          "low": five["low"].to_numpy(), "close": five["close"].to_numpy(),
                          "spread": five["spread"].to_numpy(dtype=np.float64), "sq": r ** 2,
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


def utc_offset_hours(index: pd.DatetimeIndex) -> np.ndarray:
    ny = index.tz_convert(NY)
    return (ny.tz_localize(None).asi8 - index.tz_localize(None).asi8) / 3.6e12


def clock_arrays(index: pd.DatetimeIndex) -> dict[str, np.ndarray]:
    """ny_hour, dst, day (trading-day date), weekday, gap_hours and week_open for a sorted UTC index of kept bars."""
    ny = index.tz_convert(NY)
    day = (ny.tz_localize(None) + DAY_SHIFT).normalize()
    gap = np.full(len(index), np.nan)
    gap[1:] = np.diff(index.as_unit("ns").asi8) / 3.6e12
    return {"ny_hour": ny.hour.to_numpy(), "dst": utc_offset_hours(index) == -4.0, "day": day.to_numpy(),
            "weekday": day.dayofweek.to_numpy(), "gap_hours": gap, "week_open": np.nan_to_num(gap, nan=1e9) > 24.0}


def clock_fields(index: pd.DatetimeIndex) -> pd.DataFrame:
    """``clock_arrays`` as a frame on ``index``."""
    return pd.DataFrame(clock_arrays(index), index=index)


def kept_mask(index: pd.DatetimeIndex, instrument: Instrument) -> np.ndarray:
    """The calendar part of the kept-hour rule: not the roll hour (non-crypto), not a masked slot, not a closed day."""
    ny = index.tz_convert(NY)
    ny_hour = ny.hour.to_numpy()
    keep = np.ones(len(index), dtype=bool)
    if not instrument.is_crypto:
        keep &= ny_hour != ROLL_HOUR_NY
    if instrument.masked_slots:
        dst = utc_offset_hours(index) == -4.0
        keep &= ~np.array([(bool(d), int(h)) in instrument.masked_slots for d, h in zip(dst, ny_hour)])
    if instrument.closed_days:
        keep &= ~(ny.tz_localize(None) + DAY_SHIFT).normalize().isin(pd.DatetimeIndex(sorted(instrument.closed_days)))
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


def hourly_panel(five_min: pd.DataFrame, instrument: Instrument, drops: pd.DataFrame | None = None) -> pd.DataFrame:
    """The kept hourly bars of one symbol with realised measures and clock fields.

    ``drops``: optional [start, end) UTC windows (columns ``start``, ``end``) of corrupt or spliced data; their 5-minute
    bars are removed before the hours are formed, so a hour left with fewer than 10 bars is dropped like a thin hour.
    Bars with a non-finite or non-positive close are invalid values and are removed; prices are never edited. Any
    timestamp resolution is accepted (it is converted to nanoseconds). Raises ``PanelError`` when no hour is kept.
    """
    missing = [c for c in FIVE_MIN_COLUMNS if c not in five_min.columns]
    if missing:
        raise PanelError(f"{instrument.name}: 5-minute bars lack {missing}")
    _check_utc(five_min.index, instrument.name)
    five_min = five_min.set_axis(five_min.index.as_unit("ns"))          # one timestamp unit from here on
    if len(five_min) and (five_min.index.asi8 % FIVE_MIN.value).any():
        raise ClockError(f"{instrument.name}: 5-minute bars must open on the 5-minute grid")
    five = apply_drops(five_min.loc[:, list(FIVE_MIN_COLUMNS)], drops)
    close = five["close"].to_numpy(dtype=np.float64)
    five = five[np.isfinite(close) & (close > 0)]
    if five.empty:
        raise PanelError(f"{instrument.name}: no valid 5-minute bars")
    return with_clock(hourly_measures(five), instrument)


def hourly_panels(five_min: dict[str, pd.DataFrame], instruments: dict[str, Instrument],
                  drops: dict[str, pd.DataFrame] | None = None) -> dict[str, pd.DataFrame]:
    """``hourly_panel`` for every symbol of ``five_min``."""
    drops = drops or {}
    return {s: hourly_panel(f, instruments[s], drops.get(s)) for s, f in five_min.items()}
