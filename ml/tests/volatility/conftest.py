"""Shared helpers: a synthetic 5-minute market with a clock-shaped volatility, and the step 0 fixture location.

The parity fixtures (promotion step 0) live outside the repository, under ``OKMICH_VOL_FIXTURES`` (default
``D:/data_dump/fixtures/volatility``); the tests that need them skip when they are absent.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from okmich_quant_ml.volatility import FXPIG_INSTRUMENTS, hourly_panel

FIXTURES = Path(os.environ.get("OKMICH_VOL_FIXTURES", r"D:\data_dump\fixtures\volatility"))
NY = "America/New_York"


def needs_fixtures(*parts: str):
    path = FIXTURES.joinpath(*parts)
    return pytest.mark.skipif(not path.exists(), reason=f"step 0 fixtures not found at {path}")


def synthetic_five_minute(start: str, end: str, seed: int = 0, crypto: bool = False) -> pd.DataFrame:
    """A random walk on the 5-minute grid with a New York-hour volatility shape and slow regime changes."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range(pd.Timestamp(start, tz="UTC"), pd.Timestamp(end, tz="UTC"), freq="5min", inclusive="left")
    ny = idx.tz_convert(NY)
    if not crypto:
        trading_day = (ny.tz_localize(None) + pd.Timedelta(hours=6)).normalize()
        idx = idx[(trading_day.dayofweek < 5) & (ny.hour != 17)]
        ny = idx.tz_convert(NY)
    shape = 1.0 + 1.5 * np.exp(-0.5 * ((ny.hour.to_numpy() - 9.5) / 1.5) ** 2)
    regime = np.exp(0.3 * np.sin(np.arange(len(idx)) / 5000.0))
    r = 2e-4 * shape * regime * rng.standard_normal(len(idx))
    close = 1.1 * np.exp(np.cumsum(r))
    open_ = np.r_[1.1, close[:-1]]
    noise = np.abs(rng.standard_normal(len(idx))) * 1e-4 * shape
    return pd.DataFrame({"open": open_, "high": np.maximum(open_, close) * (1 + noise),
                         "low": np.minimum(open_, close) * (1 - noise), "close": close,
                         "spread": np.full(len(idx), 8.0)}, index=idx)


def synthetic_releases(first: str = "2023-01", last: str = "2026-12") -> pd.DataFrame:
    """Every release event once a month on fixed days, 08:30 or 14:00 New York (an ECB pair at 07:45/08:30)."""
    rows = []
    for month in pd.period_range(first, last, freq="M"):
        for day, hhmm, name in ((3, "08:30", "US_NFP"), (12, "08:30", "US_CPI"), (13, "08:30", "US_PPI"),
                                (15, "08:30", "US_RETAIL_SALES"), (26, "08:30", "US_PCE"), (27, "08:30", "US_GDP"),
                                (18, "14:00", "US_FOMC_STATEMENT"), (18, "14:30", "US_FOMC_PRESS_CONFERENCE"),
                                (10, "07:45", "EU_ECB_RATE_DECISION"), (10, "08:30", "EU_ECB_PRESS_CONFERENCE"),
                                (20, "07:00", "UK_BOE_RATE_DECISION")):
            stamp = pd.Timestamp(f"{month.year}-{month.month:02d}-{day:02d} {hhmm}", tz=NY).tz_convert("UTC")
            rows.append({"timestamp_utc": stamp, "event_name": name})
    return pd.DataFrame(rows)


@pytest.fixture(scope="session")
def synthetic_calendar():
    """Holidays from the study's calendars and synthetic monthly releases, every month fetched."""
    from okmich_quant_ml.volatility import HolidayDates, MarketCalendar, ReleaseCalendar
    events = synthetic_releases()
    months = frozenset(pd.period_range("2023-01", "2026-12", freq="M"))
    return MarketCalendar(holidays=HolidayDates.standard(2020, 2030), releases=ReleaseCalendar(events, months))


@pytest.fixture(scope="session")
def synthetic_panels() -> dict[str, pd.DataFrame]:
    """Hourly panels of one FX-like and one crypto-like symbol, 2024-01 → 2025-07."""
    fx = hourly_panel(synthetic_five_minute("2024-01-01", "2025-07-01", seed=1), FXPIG_INSTRUMENTS["EURUSD"])
    btc = hourly_panel(synthetic_five_minute("2024-01-01", "2025-07-01", seed=2, crypto=True),
                       FXPIG_INSTRUMENTS["BTCUSDT"])
    return {"EURUSD": fx, "BTCUSDT": btc}
