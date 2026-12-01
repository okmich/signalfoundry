"""The universal market session definition: UTC in and out, the centres' clocks (daylight saving included) inside."""
import numpy as np
import pandas as pd
import pytest

from okmich_quant_core.market_session import (Centre, SessionBucket, cash_open_fraction, in_weekend, is_roll_hour,
                                              new_york_dst, session_bucket, to_utc, trading_day, weekend_offset_hint)


def _utc(*stamps: str) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(list(stamps), tz="UTC")


def test_to_utc_reads_naive_stamps_with_the_offset_and_aware_stamps_as_they_are():
    naive = pd.DatetimeIndex(["2025-01-15 12:00"])
    assert to_utc(naive, 2)[0] == pd.Timestamp("2025-01-15 10:00", tz="UTC")
    assert to_utc(naive)[0] == pd.Timestamp("2025-01-15 12:00", tz="UTC")          # no offset: the stamps are UTC
    athens = pd.DatetimeIndex(["2025-07-15 12:00"]).tz_localize("Europe/Athens")
    assert to_utc(athens)[0] == pd.Timestamp("2025-07-15 09:00", tz="UTC")
    assert to_utc(pd.Timestamp("2025-01-15 12:00"), -5) == pd.Timestamp("2025-01-15 17:00", tz="UTC")
    assert str(to_utc(naive).dtype) == "datetime64[ns, UTC]"
    with pytest.raises(ValueError):
        to_utc(athens, 3)


def test_the_roll_hour_follows_new_york_daylight_saving():
    summer, winter = _utc("2025-07-15 21:00", "2025-07-15 22:00"), _utc("2025-01-15 21:00", "2025-01-15 22:00")
    assert list(is_roll_hour(summer)) == [True, False]
    assert list(is_roll_hour(winter)) == [False, True]
    assert list(new_york_dst(_utc("2025-07-15 12:00", "2025-01-15 12:00"))) == [True, False]


def test_the_trading_day_starts_at_18_new_york():
    days = trading_day(_utc("2025-01-15 22:59", "2025-01-15 23:00", "2025-07-15 22:00"))
    assert list(days.strftime("%Y-%m-%d")) == ["2025-01-15", "2025-01-16", "2025-07-16"]


def test_the_weekend_runs_friday_17_to_sunday_17_new_york():
    stamps = _utc("2025-01-17 21:55", "2025-01-17 22:00", "2025-01-18 12:00", "2025-01-19 21:55", "2025-01-19 22:00")
    assert list(in_weekend(stamps)) == [False, True, True, True, False]
    assert list(in_weekend(_utc("2025-07-18 20:55", "2025-07-18 21:00"))) == [False, True]       # summer: 21:00 UTC


def test_session_buckets_on_the_new_york_clock():
    stamps = _utc("2025-07-15 05:00", "2025-07-15 06:00", "2025-07-15 12:00", "2025-07-15 16:00", "2025-07-15 22:00")
    assert list(session_bucket(stamps)) == [SessionBucket.ASIA, SessionBucket.LONDON, SessionBucket.NY_AM,
                                            SessionBucket.NY_PM, SessionBucket.ASIA]


def test_cash_open_fractions():
    tokyo = cash_open_fraction(_utc("2024-11-04 06:00", "2024-11-06 06:00", "2025-01-15 02:30", "2025-01-15 02:00"),
                               Centre.TOKYO)
    np.testing.assert_allclose(tokyo, [0.0, 0.5, 0.0, 0.5])        # close 15:00 -> 15:30; lunch 11:30-12:30
    np.testing.assert_allclose(cash_open_fraction(_utc("2025-07-15 15:00"), Centre.LONDON), [0.5])      # 16:00 BST
    np.testing.assert_allclose(cash_open_fraction(_utc("2025-01-15 14:00"), Centre.NEW_YORK), [0.5])    # 09:00 EST
    np.testing.assert_allclose(cash_open_fraction(_utc("2025-01-18 15:00"), Centre.NEW_YORK), [0.0])    # Saturday


def test_session_functions_refuse_naive_stamps():
    with pytest.raises(ValueError):
        in_weekend(pd.DatetimeIndex(["2025-01-15 12:00"]))


def test_weekend_offset_hint_finds_a_wrong_offset():
    week = pd.date_range("2025-01-12 22:00", "2025-01-17 21:55", freq="5min", tz="UTC")     # Sun 17:00 -> Fri 16:55 NY
    assert not in_weekend(week).any()
    late = week + pd.Timedelta(hours=1)                         # stamps read with an offset one hour too small
    assert in_weekend(late).sum() == 12
    assert weekend_offset_hint(late) == 1.0
    assert weekend_offset_hint(week) is None
