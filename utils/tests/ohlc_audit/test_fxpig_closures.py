"""FXPIG closures: the span of each holiday window the venue is closed on every observed date.

The unit tests pin the rules. The data test checks every closure against the FXPIG store: a bar inside a closure is
allowed only on the exception dates listed here, each with the reason the data gives. It skips without the store.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from okmich_quant_utils.ohlc_audit import closure_windows
from okmich_quant_utils.ohlc_audit.profile import MarketDataDirNotConfiguredError
from okmich_quant_utils.ohlc_audit.profiles import get_profile
from okmich_quant_utils.ohlc_audit.profiles.fxpig import SESSIONS

NY, HK = "America/New_York", "Asia/Hong_Kong"

# (session, rule) -> dates whose bars enter the closure: the venue's behaviour that day, measured, not a rule
EXCEPTIONS = {
    ("us_index", "XNYS early close"): {"2023-05-29"},                         # Memorial Day 2023: traded to 14:05
    ("jpn225", "XNYS early close"): {"2023-05-29"},                           # the same day: traded to 14:00
    ("metal", "XNYS full closure (trading day)"): {"2023-12-25"},             # reopened at 12:25
    ("fx", "FX Christmas / New Year (trading day)"): {"2023-12-25"},          # reopened at 12:25
    ("hkg50", "HKEX holiday"): {"2023-05-26", "2024-09-18"},                  # stopped at 04:05 and 06:40 HKT
    ("hkg50", "HKEX half day"): {"2025-01-28"},                               # Lunar New Year's Eve 2025: to 13:00 HKT
    ("hkg50", "US short day: stop after the HK day session"): {"2023-05-29"},  # Memorial Day 2023: to 17:30 HKT
}


def _windows(session: str, start: str, end: str, unscheduled: bool = True) -> pd.DataFrame:
    return closure_windows(SESSIONS[session], pd.Timestamp(start, tz="UTC"), pd.Timestamp(end, tz="UTC"), unscheduled)


def _one(frame: pd.DataFrame, rule: str, date: str, tz: str = NY) -> tuple[str, str]:
    row = frame[(frame["rule"] == rule) & (frame["date"] == pd.Timestamp(date).date())]
    assert len(row) == 1, (rule, date, row)
    a, b = row.iloc[0]["start"].tz_convert(tz), row.iloc[0]["end"].tz_convert(tz)
    return f"{a:%m-%d %H:%M}", f"{b:%m-%d %H:%M}"


def test_equity_index_closures():
    w = _windows("us_index", "2024-01-01", "2026-12-31")
    assert _one(w, "XNYS early close", "2024-01-15") == ("01-15 13:05", "01-15 17:00")                    # MLK
    assert _one(w, "CME early close (Dec 24, Jul 3, Black Friday)", "2024-11-29") == ("11-29 13:20", "11-29 17:00")
    assert _one(w, "XNYS full closure (trading day)", "2025-04-18") == ("04-17 18:00", "04-18 17:00")     # Good Friday
    assert _one(w, "XNYS full closure (trading day)", "2026-04-03") == ("04-03 09:15", "04-03 17:00")     # jobs report
    assert _one(w, "CME Globex outage 2025-11-28", "2025-11-28") == ("11-27 21:45", "11-28 08:30")
    assert _one(w, "CME equity early close 2025-01-09", "2025-01-09") == ("01-09 09:35", "01-09 17:00")


def test_an_outage_stays_out_of_a_trading_schedule_unless_asked_for():
    """Nobody knew of the 2025-11-28 CME outage beforehand: a forecast schedule must not skip it in advance."""
    scheduled = _windows("us_index", "2025-11-20", "2025-12-05", unscheduled=False)
    assert "CME Globex outage 2025-11-28" not in set(scheduled["rule"])
    assert "CME early close (Dec 24, Jul 3, Black Friday)" in set(scheduled["rule"])
    prof = get_profile("FXPIG-Server", require_data=False)
    a, b = pd.Timestamp("2025-11-20", tz="UTC"), pd.Timestamp("2025-12-05", tz="UTC")
    assert "CME Globex outage 2025-11-28" not in set(prof.closures("US500", a, b)["rule"])
    assert "CME Globex outage 2025-11-28" in set(prof.closures("US500", a, b, unscheduled=True)["rule"])


def test_jpn225_and_metals_leave_out_the_days_they_trade():
    jpn, metal = _windows("jpn225", "2023-01-01", "2026-12-31"), _windows("metal", "2023-01-01", "2026-12-31")
    jul3 = [pd.Timestamp(f"{y}-07-03").date() for y in (2023, 2024, 2025)]
    assert not jpn[jpn["rule"].str.startswith("CME early close") & jpn["date"].isin(jul3)].shape[0]
    assert not metal[metal["date"].isin(jul3)].shape[0]
    assert "CME equity early close 2025-01-09" not in set(jpn["rule"])
    assert "CME Globex outage 2025-11-28" not in set(metal["rule"])
    assert "XNYS early close" not in set(metal["rule"])                     # no span closed every time
    assert _one(metal, "XNYS full closure (trading day)", "2024-03-29") == ("03-28 20:50", "03-29 17:00")
    assert _one(metal, "XNYS full closure (trading day)", "2024-12-25") == ("12-24 18:00", "12-25 15:40")
    rules = {r.name for r in SESSIONS["metal"].holiday_rules} | {r.name for r in SESSIONS["de30"].holiday_rules}
    assert "CME Globex outage 2025-11-28" not in rules


def test_hkg50_us_short_days():
    w = _windows("hkg50", "2024-01-01", "2026-12-31")
    rule = "US short day: stop after the HK day session"
    assert _one(w, rule, "2024-05-27", HK) == ("05-27 16:35", "05-28 09:15")                      # Memorial Day
    assert _one(w, rule, "2024-11-29") == ("11-29 16:05", "11-29 17:00")                          # Black Friday
    assert not len(w[(w["rule"] == rule) & (w["date"] == pd.Timestamp("2024-01-15").date())])     # MLK: ordinary
    assert _one(w, "HKEX half day", "2024-12-24", HK) == ("12-24 12:05", "12-25 09:15")    # then the holiday rule
    assert "HKEX weather closure" not in set(w["rule"])


def test_closure_frame_shape():
    w = _windows("fx", "2024-12-20", "2025-01-10")
    assert list(w.columns) == ["start", "end", "rule", "date"]
    assert str(w["start"].dt.tz) == "UTC" and (w["end"] > w["start"]).all()
    assert len(w) == 2 and _one(w, "FX Christmas / New Year (trading day)", "2024-12-25") == ("12-24 17:05", "12-25 15:40")
    assert _windows("crypto", "2024-01-01", "2024-12-31").empty


def _profile():
    try:
        prof = get_profile("FXPIG-Server")
    except MarketDataDirNotConfiguredError:
        pytest.skip("no market-data root configured")
    if not prof.data_dir.exists():
        pytest.skip(f"no FXPIG store at {prof.data_dir}")
    return prof


@pytest.mark.parametrize("symbol", [s for s, spec in get_profile("FXPIG-Server", require_data=False).symbols.items()
                                    if spec.session != "crypto"])
def test_closures_hold_on_the_store(symbol):
    """Every closure window of the symbol holds no bar, except on the documented exception dates."""
    prof = _profile()
    raw = prof.load_raw(symbol, columns=["close"])
    utc = prof.clock.to_utc(raw.index, symbol, include_proposed=True)
    bars = pd.DatetimeIndex(np.unique(utc[utc.notna()])).as_unit("ns")
    session = prof.symbol(symbol).session
    w = prof.closures(symbol, bars[0], bars[-1], unscheduled=True)
    w = w[(w["start"] >= bars[0]) & (w["end"] <= bars[-1])]
    inside = np.searchsorted(bars.asi8, pd.DatetimeIndex(w["end"]).asi8) - \
        np.searchsorted(bars.asi8, pd.DatetimeIndex(w["start"]).asi8)
    hit = w[inside > 0]
    unexpected = {(r, str(d)) for r, d in zip(hit["rule"], hit["date"])
                  if str(d) not in EXCEPTIONS.get((session, r), set())}
    assert not unexpected, f"{symbol}: bars inside closures on {sorted(unexpected)}"
