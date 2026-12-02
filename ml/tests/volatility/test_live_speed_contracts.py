"""The pieces the live path was sped up with give the same numbers as the direct computation: the process-wide hour
clock, the session-cell means and the holiday flags; the book's variance (rv + gap², the panel untouched); plus the
causal span rule (a span counts only once it has closed by the anchor, never by knowing the market stays shut after
it)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from okmich_quant_core.market_session import Centre
from okmich_quant_ml.volatility import FXPIG_INSTRUMENTS, CalendarCoverageError, HolidayDates
from okmich_quant_ml.volatility.books import Cadence, span_targets, span_window, target_variance, with_gap
from okmich_quant_ml.volatility.clock import HOUR_CLOCK, HOUR_NS, _HourClock, compute_fields
from okmich_quant_ml.volatility.inputs import _run_means

from .conftest import NY


def _same(a, b) -> None:
    for f in ("ny_hour", "dst", "day", "weekday", "ny_month"):
        np.testing.assert_array_equal(getattr(a, f), getattr(b, f), err_msg=f)
    for c in Centre:
        np.testing.assert_array_equal(a.open_share[c], b.open_share[c], err_msg=str(c))


def test_the_hour_clock_equals_the_direct_computation_across_extensions_and_dst():
    clock = _HourClock()
    rng = np.random.default_rng(3)
    spring = pd.Timestamp("2025-03-09 06:00", tz="UTC").value // HOUR_NS        # New York springs forward at 07:00
    for lo, hi in ((spring - 30, spring + 30), (spring - 3000, spring - 2000), (spring + 9000, spring + 9100)):
        hours = rng.integers(lo, hi, size=200) * HOUR_NS                    # unsorted, repeated, outside the range
        _same(clock.fields(hours), compute_fields(hours))
    autumn = pd.date_range("2025-10-31 22:00", "2025-11-03 12:00", freq="h", tz="UTC")   # month end + fall back
    _same(clock.fields(autumn.asi8), compute_fields(autumn.asi8))
    odd = np.array([pd.Timestamp("2025-06-02 13:30", tz="UTC").value])     # not a whole hour: computed directly
    _same(clock.fields(odd), compute_fields(odd))
    assert len(HOUR_CLOCK.fields(np.zeros(0, dtype=np.int64)).ny_hour) == 0


def test_session_cell_means_equal_pandas_to_the_bit():
    rng = np.random.default_rng(0)
    n = 5000
    instance = np.repeat(np.arange(n), rng.integers(1, 9, size=n))[:n]
    v = rng.lognormal(0, 1.5, size=n)
    v[rng.random(n) < 0.02] = np.nan
    s = pd.Series(v)
    starts = np.r_[True, instance[1:] != instance[:-1]]
    first = np.flatnonzero(starts)
    so_far, mean = _run_means(v, np.arange(n) - first[np.cumsum(starts) - 1], np.r_[first[1:] - 1, n - 1])
    want = (s.groupby(instance).cumsum() / s.groupby(instance).cumcount().add(1)).to_numpy()
    np.testing.assert_array_equal(so_far, want)
    np.testing.assert_array_equal(mean, s.groupby(instance).mean().to_numpy())


def test_holiday_flags():
    hol = HolidayDates.standard(2024, 2026)
    days = np.array(["2025-12-25", "2025-12-24", "NaT", "2025-05-26", "2025-01-13"], dtype="datetime64[ns]")
    flags = hol.flags(days)
    assert flags[0].tolist() == [1.0, 1.0, 0.0] and flags[1].tolist() == [0.0, 0.0, 0.0]   # NYSE, UK, Japan
    assert np.isnan(flags[2]).all() and flags[3].tolist() == [1.0, 1.0, 0.0] and flags[4].tolist() == [0.0, 0.0, 1.0]
    np.testing.assert_array_equal(hol.flags(pd.DatetimeIndex(days)), flags)
    with pytest.raises(CalendarCoverageError, match="2024-2026"):
        hol.flags(np.array(["2027-01-04"], dtype="datetime64[ns]"))


def test_the_books_variance_adds_each_gap_once_and_leaves_the_panel_as_it_is(synthetic_panels):
    panel = synthetic_panels["EURUSD"].copy()
    rng = np.random.default_rng(4)
    gap = np.where(panel["week_open"], rng.normal(0, 0.01, len(panel)), 0.0)          # the synthetic market has none
    panel["gap"] = np.r_[np.nan, gap[1:]]
    before = panel["rv"].to_numpy().copy()
    out = with_gap(panel)
    np.testing.assert_array_equal(out["rv"], before + np.r_[0.0, gap[1:]] ** 2)
    np.testing.assert_array_equal(panel["rv"], before)
    assert (out["rv"] > panel["rv"]).sum() == panel["week_open"].iloc[1:].sum() > 50


def test_a_span_counts_only_once_it_has_closed_by_the_anchor(synthetic_panels):
    """The market shut from Friday to Tuesday across a Monday anchor: weekly origins whose week ends before the last
    hour closed by the anchor train (some end after the last bar), and none whose week ends after it, although the
    panel shows no bar until Tuesday."""
    inst = FXPIG_INSTRUMENTS["EURUSD"]
    anchor = pd.Timestamp("2025-05-26", tz=NY).tz_convert("UTC")
    panel = synthetic_panels["EURUSD"]
    shut = (panel.index > pd.Timestamp("2025-05-23 16:00", tz=NY)) & (panel.index < pd.Timestamp("2025-05-27 02:00",
                                                                                                   tz=NY))
    gap = with_gap(panel[~shut])
    window = span_window(gap, inst, anchor, 12)
    _, train = span_targets(window, Cadence.WEEKLY)
    ends = window.work.index[train] + pd.Timedelta(days=7)
    last_bar = window.work.index[-1]
    assert ends.max() <= anchor - pd.Timedelta(hours=1)
    assert (ends > last_bar).any()
    full = with_gap(panel[~shut]).index
    late = full[(full + pd.Timedelta(days=7) > anchor - pd.Timedelta(hours=1)) & (full < last_bar)]
    assert len(late) and not set(late) & set(window.work.index[train])
    v = target_variance(gap, inst, Cadence.WEEKLY, anchor)
    v_cut = target_variance(gap[gap.index < anchor], inst, Cadence.WEEKLY, anchor)
    assert v == v_cut                                                        # bars after the anchor change nothing
