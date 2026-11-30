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


@pytest.fixture(scope="session")
def synthetic_panels() -> dict[str, pd.DataFrame]:
    """Hourly panels of one FX-like and one crypto-like symbol, 2024-01 → 2025-07."""
    fx = hourly_panel(synthetic_five_minute("2024-01-01", "2025-07-01", seed=1), FXPIG_INSTRUMENTS["EURUSD"])
    btc = hourly_panel(synthetic_five_minute("2024-01-01", "2025-07-01", seed=2, crypto=True),
                       FXPIG_INSTRUMENTS["BTCUSDT"])
    return {"EURUSD": fx, "BTCUSDT": btc}
