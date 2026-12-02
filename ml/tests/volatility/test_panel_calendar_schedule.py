"""Foundations: the hourly panel (parity with the study's builder, validation, drops), the calendar reader and coverage
rule, and the refit grid."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from okmich_quant_ml.volatility import (FXPIG_INSTRUMENTS, CalendarCoverageError, ClockError, PanelError,
                                        ReleaseEvent, anchors, check_coverage, coverage_end, due_anchor,
                                        hourly_panel, load_calendar, schedule_grid)

from .conftest import FIXTURES, NY, needs_fixtures, synthetic_five_minute


@needs_fixtures("five_min")
@pytest.mark.parametrize("symbol", ["EURUSD", "GBPUSD", "US500", "DE30", "XAUUSD", "XAGUSD", "BTCUSDT"])
def test_hourly_panel_equals_the_study_builder(symbol):
    five = pd.read_parquet(FIXTURES / "five_min" / f"{symbol}.parquet")
    expected = pd.read_parquet(FIXTURES / "five_min" / f"{symbol}_hourly.parquet")
    got = hourly_panel(five, FXPIG_INSTRUMENTS[symbol])
    assert list(got.columns) == list(expected.columns) + ["gap"]
    pd.testing.assert_frame_equal(got[expected.columns], expected, check_dtype=False, rtol=1e-12, atol=0)
    # gap: the move from the previous kept close to where the hour's first 5-minute return starts
    stamps = five.index.asi8
    contiguous = np.r_[False, np.diff(stamps) == pd.Timedelta(minutes=5).value]
    start = pd.Series(np.where(contiguous, np.r_[np.nan, five["close"].to_numpy()[:-1]], five["open"].to_numpy()),
                      index=five.index).groupby(five.index.floor("h")).first()
    want = np.log(start.reindex(got.index).to_numpy()[1:] / got["close"].to_numpy()[:-1])
    np.testing.assert_allclose(got["gap"].to_numpy()[1:], want, rtol=1e-12, atol=1e-15)
    assert np.isnan(got["gap"].iloc[0]) and (got["gap"].iloc[1:].abs() > 0).any()


def test_panel_validation():
    five = synthetic_five_minute("2025-01-06", "2025-01-08")
    inst = FXPIG_INSTRUMENTS["EURUSD"]
    with pytest.raises(ClockError):
        hourly_panel(five.set_axis(five.index + pd.Timedelta(minutes=1)), inst)    # off the 5-minute grid
    with pytest.raises(ClockError):
        hourly_panel(five.iloc[::-1], inst)                                       # not sorted
    with pytest.raises(PanelError):
        hourly_panel(five.drop(columns=["close"]), inst)
    with pytest.raises(ClockError):
        hourly_panel(five.reset_index(drop=True), inst)                            # no DatetimeIndex


def test_panel_kept_hours_and_drops():
    five = synthetic_five_minute("2025-01-06", "2025-01-11")
    inst = FXPIG_INSTRUMENTS["EURUSD"]
    panel = hourly_panel(five, inst)
    assert not (panel["ny_hour"] == 17).any()
    assert (panel["n_sub"] >= 10).all()
    hour = pd.Timestamp("2025-01-07 15:00", tz="UTC")
    drops = pd.DataFrame({"start": [hour], "end": [hour + pd.Timedelta(minutes=15)]})
    dropped = hourly_panel(five, inst, drops)
    assert hour in panel.index
    assert hour not in dropped.index                       # 9 of 12 bars left: a thin hour
    assert len(dropped) == len(panel) - 1


def test_calendar_union_dedup_and_filter():
    t = pd.Timestamp("2025-01-10 13:30", tz="UTC")
    a = pd.DataFrame({"timestamp_utc": [t, t], "event_name": ["US_NFP", "SOMETHING_ELSE"]})
    b = pd.DataFrame({"timestamp_utc": [t], "event_name": ["US_NFP"], "source": ["bls.gov"]})
    cal = load_calendar(pd.concat([a, b], ignore_index=True))
    assert list(cal["event_name"]) == [ReleaseEvent.US_NFP]
    assert str(cal["timestamp_utc"].dt.tz) == "UTC"


def test_coverage_end_is_the_last_month_with_every_monthly_release():
    rows = []
    for month in ("2025-01", "2025-02", "2025-03"):
        names = ["US_NFP", "US_CPI", "US_PPI", "US_PCE", "US_RETAIL_SALES"]
        if month == "2025-03":
            names = names[:3]                              # March not fully fetched
        rows += [{"timestamp_utc": pd.Timestamp(f"{month}-1{i} 13:30", tz="UTC"), "event_name": n}
                 for i, n in enumerate(names)]
    end = coverage_end(load_calendar(pd.DataFrame(rows)))
    assert end == pd.Timestamp("2025-03-01", tz=NY).tz_convert("UTC")
    check_coverage(end, end - pd.Timedelta(hours=1))
    with pytest.raises(CalendarCoverageError):
        check_coverage(end, end)


def test_anchors_follow_the_study_grid():
    marks = anchors(pd.Timestamp("2025-03-03", tz=NY), pd.Timestamp("2025-06-01", tz="UTC"))
    ny = marks.tz_convert(NY)
    assert ny[0] == pd.Timestamp("2025-03-03", tz=NY)
    assert (np.diff(ny.tz_localize(None).asi8) == pd.Timedelta(days=28).value).all()
    assert (ny.hour == 0).all() and (ny.dayofweek == 0).all()
    assert marks[-1] > pd.Timestamp("2025-06-01", tz="UTC") >= marks[-2]
    later = anchors(pd.Timestamp("2025-04-10", tz=NY), pd.Timestamp("2025-06-01", tz="UTC"))
    assert later[0] == pd.Timestamp("2025-03-31", tz=NY)
    assert due_anchor(pd.Timestamp("2025-04-10 12:00", tz="UTC")) == pd.Timestamp("2025-03-31", tz=NY)


def test_schedule_grid_skips_roll_hour_and_weekend():
    g = schedule_grid(FXPIG_INSTRUMENTS["EURUSD"], pd.Timestamp("2025-01-03", tz="UTC"),
                      pd.Timestamp("2025-01-07", tz="UTC"))
    ny = g.tz_convert(NY)
    assert not (ny.hour == 17).any()
    weekend = ((ny.dayofweek == 4) & (ny.hour >= 17)) | (ny.dayofweek == 5) | ((ny.dayofweek == 6) & (ny.hour < 18))
    assert not weekend.any()
    assert pd.Timestamp("2025-01-05 18:00", tz=NY) in ny
    crypto = schedule_grid(FXPIG_INSTRUMENTS["BTCUSDT"], pd.Timestamp("2025-01-03", tz="UTC"),
                           pd.Timestamp("2025-01-07", tz="UTC"))
    assert len(crypto) == 4 * 24 + 1
