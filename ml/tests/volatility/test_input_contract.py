"""The production input contract: stamps read by their own timezone, OHLC with optional spread and volume, bars of 5
minutes or finer, the clock guard and the stale-feed guard."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from okmich_quant_ml.volatility import (FXPIG_INSTRUMENTS, ClockError, PanelError, StaleDataError, VolConfig, VolEngine,
                                        hourly_panel)

from .conftest import NY, synthetic_five_minute

INST = FXPIG_INSTRUMENTS["EURUSD"]
ANCHOR = pd.Timestamp("2025-03-31", tz=NY).tz_convert("UTC")


@pytest.fixture(scope="module")
def five():
    return synthetic_five_minute("2025-01-05", "2025-01-25", seed=7)


def test_stamps_are_read_by_their_own_timezone(five):
    utc = hourly_panel(five, INST)
    pd.testing.assert_frame_equal(hourly_panel(five.tz_convert("+02:00"), INST), utc)          # a UTC+2 label
    pd.testing.assert_frame_equal(hourly_panel(five.tz_convert("Europe/Athens"), INST), utc)
    pd.testing.assert_frame_equal(hourly_panel(five.tz_localize(None), INST), utc)             # naive: UTC


def test_a_new_york_close_server_across_a_dst_switch():
    """A server on New York time + 7 h: with each bar's true time the history passes the switch; under one fixed
    +02:00 label (right in winter) the summer bars run an hour late and are refused."""
    five = synthetic_five_minute("2025-02-23", "2025-03-22", seed=9)
    digits = five.index.tz_convert(NY).tz_localize(None) + pd.Timedelta(hours=7)               # the server's clock
    true = five.set_axis((digits - pd.Timedelta(hours=7)).tz_localize(NY))
    pd.testing.assert_frame_equal(hourly_panel(true, INST), hourly_panel(five, INST))
    with pytest.raises(ClockError, match="weekend close.*daylight-saving"):
        hourly_panel(five.set_axis(digits.tz_localize("+02:00")), INST)


def test_spread_and_volume_are_optional(five):
    full = hourly_panel(five, INST)
    bare = hourly_panel(five.drop(columns=["spread"]), INST)
    assert bare["spread"].isna().all()
    pd.testing.assert_frame_equal(bare.drop(columns=["spread"]), full.drop(columns=["spread"]))
    pd.testing.assert_frame_equal(hourly_panel(five.assign(volume=100.0), INST), full)


def test_finer_bars_are_aggregated_and_coarser_refused(five):
    rng = np.random.default_rng(3)
    one = pd.DataFrame(index=pd.date_range("2025-01-06 00:00", "2025-01-10 21:55", freq="1min", tz="UTC"))
    one = one[~(one.index.tz_convert(NY).hour == 17)]
    close = 1.1 * np.exp(np.cumsum(2e-4 * rng.standard_normal(len(one))))
    one = one.assign(open=np.r_[1.1, close[:-1]], close=close)
    one = one.assign(high=one[["open", "close"]].max(axis=1), low=one[["open", "close"]].min(axis=1), spread=5.0)
    agg = one.groupby(one.index.floor("5min")).agg(open=("open", "first"), high=("high", "max"), low=("low", "min"),
                                                   close=("close", "last"), spread=("spread", "median"))
    pd.testing.assert_frame_equal(hourly_panel(one, INST), hourly_panel(agg, INST))
    fifteen = five[five.index.minute % 15 == 0]
    with pytest.raises(PanelError):
        hourly_panel(fifteen, INST)


def test_a_wrong_timezone_raises_and_says_how_far_off(five):
    """Synthetic bars trade Sunday 18:00 to Friday 17:00 New York with the daily break, like an index CFD. The server
    clock runs UTC+2."""
    digits = five.index.tz_localize(None) + pd.Timedelta(hours=2)
    index = FXPIG_INSTRUMENTS["US500"]
    with pytest.raises(ClockError, match=r"weekend.*\+1 h off their timezone label"):
        hourly_panel(five.set_axis(digits.tz_localize("+01:00")), index)                       # late: the Friday close
    with pytest.raises(ClockError, match=r"roll hour.*-1 h off their timezone label"):
        hourly_panel(five.set_axis(digits.tz_localize("+03:00")), index)                       # early: the break fills
    with pytest.raises(ClockError, match=r"weekend.*\+2 h off UTC \(naive"):
        hourly_panel(five.set_axis(digits), INST)                                              # naive server time
    hourly_panel(five.set_axis(digits.tz_localize("+02:00")), index)
    crypto = synthetic_five_minute("2025-01-05", "2025-01-12", seed=8, crypto=True)
    hourly_panel(crypto, FXPIG_INSTRUMENTS["BTCUSDT"])                                         # crypto: every hour


def test_known_bad_windows_go_in_drops(five):
    saturday = pd.Timestamp("2025-01-11 12:00", tz="UTC")
    stray = pd.DataFrame({"open": 1.1, "high": 1.1, "low": 1.1, "close": 1.1, "spread": 5.0},
                         index=pd.DatetimeIndex([saturday]))
    bad = pd.concat([five, stray]).sort_index()
    with pytest.raises(ClockError):
        hourly_panel(bad, INST)
    drops = pd.DataFrame({"start": [saturday], "end": [saturday + pd.Timedelta(minutes=5)]})
    pd.testing.assert_frame_equal(hourly_panel(bad, INST, drops), hourly_panel(five, INST))


def test_a_clock_break_inside_drops_is_removed_before_the_order_check(five):
    """Two clocks interleaved after a break convert to duplicated, unsorted stamps: refused, unless the window is in
    drops, where both copies go."""
    a, b = pd.Timestamp("2025-01-14 10:00", tz="UTC"), pd.Timestamp("2025-01-14 18:30", tz="UTC")
    window = five[(five.index >= a) & (five.index < b)]
    broken = pd.concat([five, window.assign(close=window["close"] * 1.01)])           # the second clock's copies
    with pytest.raises(ClockError, match="sorted and unique"):
        hourly_panel(broken, INST)
    drops = pd.DataFrame({"start": [a], "end": [b]})
    pd.testing.assert_frame_equal(hourly_panel(broken, INST, drops), hourly_panel(five, INST, drops))
    outside = pd.DataFrame({"start": [a], "end": [a + pd.Timedelta(hours=1)]})
    with pytest.raises(ClockError, match="sorted and unique"):
        hourly_panel(broken, INST, outside)


def test_decision_times_are_read_by_their_timezone(synthetic_panels):
    config = VolConfig(symbols=("EURUSD",))
    engine = VolEngine(config).fit(synthetic_panels, as_of=ANCHOR)
    athens = VolEngine(config).fit(synthetic_panels, as_of=ANCHOR.tz_convert("Europe/Athens"))
    at = pd.Timestamp("2025-04-15 08:30", tz="UTC")
    frame = engine.forecast(synthetic_panels, at=at).frame
    pd.testing.assert_frame_equal(athens.forecast(synthetic_panels, at=at.tz_convert("Asia/Tokyo")).frame, frame)
    naive = engine.forecast(synthetic_panels, at=at.tz_localize(None)).frame                   # naive: UTC
    pd.testing.assert_frame_equal(naive, frame)


def test_a_stopped_feed_raises_but_a_weekend_does_not(synthetic_panels):
    engine = VolEngine(VolConfig(symbols=("EURUSD",))).fit(synthetic_panels, as_of=ANCHOR)
    tuesday = pd.Timestamp("2025-04-15 08:30", tz="UTC")
    cut = {"EURUSD": synthetic_panels["EURUSD"][synthetic_panels["EURUSD"].index < tuesday - pd.Timedelta(hours=6)]}
    with pytest.raises(StaleDataError):
        engine.forecast(cut, at=tuesday)
    engine.forecast(cut, at=tuesday - pd.Timedelta(hours=4))                       # 2 missing hours are tolerated
    friday_close = pd.Timestamp("2025-04-18 21:00", tz="UTC")                       # 17:00 NY (EDT)
    weekend = {"EURUSD": synthetic_panels["EURUSD"][synthetic_panels["EURUSD"].index < friday_close]}
    engine.forecast(weekend, at=pd.Timestamp("2025-04-20 12:00", tz="UTC"))         # Sunday: nothing has closed since


def test_the_refit_grid_origin_is_config(synthetic_panels):
    other = VolConfig(symbols=("EURUSD",), anchor_origin=pd.Timestamp("2025-03-10", tz=NY))
    assert other.digest() != VolConfig(symbols=("EURUSD",)).digest()
    assert VolEngine(other).due_anchor(pd.Timestamp("2025-04-01", tz="UTC")) == pd.Timestamp("2025-03-10", tz=NY)


def test_aware_stamps_off_their_label_are_named_as_such(five):
    late = five.set_axis(five.index + pd.Timedelta(hours=1))                 # labelled UTC, really an hour behind
    with pytest.raises(ClockError, match=r"run \+1 h off their timezone label"):
        hourly_panel(late, INST)


def test_impossible_prices_never_reach_an_hour(five):
    """A zero open, a negative low and a high below the low are impossible: those bars are dropped before the hours
    are formed, so no hour carries an infinite or NaN measure."""
    bad = five.copy()
    hits = bad.index[[30, 31, 32]]
    bad.loc[hits[0], "open"] = 0.0
    bad.loc[hits[1], "low"] = -1.0
    bad.loc[hits[2], ["high", "low"]] = [1.0, 2.0]
    got = hourly_panel(bad, INST)
    assert np.isfinite(got[["rv", "parkinson", "bpv", "rq"]].to_numpy()).all()
    pd.testing.assert_frame_equal(got, hourly_panel(five.drop(hits), INST))
