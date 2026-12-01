"""The production input contract: stamps in the source's own time with a UTC offset, OHLC with optional spread and
volume, bars of 5 minutes or finer, the weekend clock guard and the stale-feed guard."""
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


def test_broker_time_with_its_offset_equals_utc(five):
    utc = hourly_panel(five, INST)
    broker = five.set_axis(five.index.tz_localize(None) + pd.Timedelta(hours=2))      # a UTC+2 server (winter)
    pd.testing.assert_frame_equal(hourly_panel(broker, INST, utc_offset=2), utc)
    pd.testing.assert_frame_equal(hourly_panel(five.tz_localize(None), INST), utc)     # no offset: read as UTC
    athens = five.tz_convert("Europe/Athens")
    pd.testing.assert_frame_equal(hourly_panel(athens, INST), utc)                     # aware: as it is
    with pytest.raises(ValueError):
        hourly_panel(athens, INST, utc_offset=2)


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


def test_a_wrong_offset_raises_and_names_the_right_one(five):
    """Synthetic bars trade Sunday 18:00 to Friday 17:00 New York with the daily break, like an index CFD."""
    broker = five.set_axis(five.index.tz_localize(None) + pd.Timedelta(hours=2))      # true offset: UTC+2
    index = FXPIG_INSTRUMENTS["US500"]
    with pytest.raises(ClockError, match="weekend.*utc_offset=2"):
        hourly_panel(broker, index, utc_offset=1)                                      # read late: Friday close moves
    with pytest.raises(ClockError, match="roll hour.*utc_offset=2"):
        hourly_panel(broker, index, utc_offset=3)                                      # read early: the break fills
    with pytest.raises(ClockError, match="weekend.*utc_offset=2"):
        hourly_panel(broker, INST, utc_offset=1)                                       # FX read late
    hourly_panel(broker, index, utc_offset=2)
    crypto = synthetic_five_minute("2025-01-05", "2025-01-12", seed=8, crypto=True)
    hourly_panel(crypto, FXPIG_INSTRUMENTS["BTCUSDT"])                                 # crypto trades the weekend


def test_known_bad_windows_go_in_drops(five):
    saturday = pd.Timestamp("2025-01-11 12:00", tz="UTC")
    stray = pd.DataFrame({"open": 1.1, "high": 1.1, "low": 1.1, "close": 1.1, "spread": 5.0},
                         index=pd.DatetimeIndex([saturday]))
    bad = pd.concat([five, stray]).sort_index()
    with pytest.raises(ClockError):
        hourly_panel(bad, INST)
    drops = pd.DataFrame({"start": [saturday], "end": [saturday + pd.Timedelta(minutes=5)]})
    pd.testing.assert_frame_equal(hourly_panel(bad, INST, drops), hourly_panel(five, INST))


def test_naive_decision_times_use_the_config_offset(synthetic_panels):
    utc_engine = VolEngine(VolConfig(symbols=("EURUSD",))).fit(synthetic_panels, as_of=ANCHOR)
    broker_engine = VolEngine(VolConfig(symbols=("EURUSD",), utc_offset=3)).fit(
        synthetic_panels, as_of=(ANCHOR + pd.Timedelta(hours=3)).tz_localize(None))
    at = pd.Timestamp("2025-04-15 08:30", tz="UTC")
    a = utc_engine.forecast(synthetic_panels, at=at).frame
    b = broker_engine.forecast(synthetic_panels, at=(at + pd.Timedelta(hours=3)).tz_localize(None)).frame
    pd.testing.assert_frame_equal(a, b)
    assert utc_engine.state.config_hash == broker_engine.state.config_hash        # the offset is not part of a fit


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
