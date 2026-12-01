"""F2, F3 and the B3 builder against the study (gate 1, PANEL mode), from the local step 0 fixtures.

The B3 test compares every input column at four anchors of seven symbols. The forecast test runs the first four
anchors (an α retune, two reuses and a retune) by default; ``OKMICH_VOL_FULL_PARITY=1`` runs every anchor (about ten
minutes per forecaster), the run whose result goes in the pull request.
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd
import pytest

from okmich_quant_ml.volatility import (B3_COLUMNS, FXPIG_INSTRUMENTS, ForecasterKind, HolidayDates, Horizon,
                                        MarketCalendar, NextBars, ReleaseCalendar, VolConfig, VolEngine, fit_symbol)
from okmich_quant_ml.volatility.inputs import CROSS_SPAN, b3_matrix, basket_star, cross_asset_factor, next_rows
from okmich_quant_ml.volatility.profile import SeasonalProfile
from okmich_quant_ml.volatility.schedule import train_start

from .conftest import FIXTURES, NY, needs_fixtures

START = pd.Timestamp("2025-03-03", tz=NY)


@pytest.fixture(scope="module")
def study():
    manifest = json.loads((FIXTURES / "manifest.json").read_text())
    panels = {s: pd.read_parquet(FIXTURES / "panels" / f"{s}.parquet") for s in manifest["pool"]}
    events = pd.read_parquet(FIXTURES / "calendar.parquet")
    releases = ReleaseCalendar(events, frozenset(pd.period_range("2010-01", "2028-12", freq="M")))
    return manifest, panels, MarketCalendar(holidays=HolidayDates.standard(), releases=releases)


@needs_fixtures("b3")
def test_b3_equals_the_study_builder(study):
    manifest, panels, calendar = study
    worst = 0.0
    for path in sorted((FIXTURES / "b3").glob("*.npz")):
        ref = np.load(path, allow_pickle=False)
        sym = path.stem.rsplit("_a", 1)[0]
        assert tuple(str(n) for n in ref["b3_names"]) == B3_COLUMNS
        anchor, inst, panel = pd.Timestamp(str(ref["anchor"])), FXPIG_INSTRUMENTS[sym], panels[sym]
        idx = pd.DatetimeIndex(ref["index"]).tz_localize("UTC")
        work = panel.iloc[panel.index.searchsorted(idx[0]):panel.index.searchsorted(idx[-1], side="right")]
        fit = fit_symbol(panel, inst, anchor, (), 12)
        profiles = {}
        for b in manifest["basket"]:
            rows = panels[b][(panels[b].index >= train_start(anchor)) & (panels[b].index < anchor)]
            if len(rows) > 4 * FXPIG_INSTRUMENTS[b].bars_per_week:
                profiles[b] = SeasonalProfile.fit(rows)
        star = basket_star(panels, profiles, idx[0] - CROSS_SPAN, idx[-1])
        now, day = cross_asset_factor(sym, star, idx, inst.bars_per_day)
        got = b3_matrix(work, fit.profile.expected(work), fit.floor_star, inst, next_rows(idx, inst.bars_per_day),
                        calendar.holidays, calendar.releases, now, day)
        rows = np.r_[ref["pos_fit"], ref["pos_cal"], ref["pos_test"]]
        a, b = got[rows], ref["b3"][rows]
        np.testing.assert_array_equal(np.isnan(a), np.isnan(b))
        both = ~np.isnan(b)
        worst = max(worst, float(np.max(np.abs(a[both] - b[both]) / np.maximum(np.abs(b[both]), 1e-12))))
    assert worst <= 1e-10, worst


@needs_fixtures("forecasts")
@pytest.mark.parametrize("kind, column", [(ForecasterKind.RIDGE_OWN, "f3"), (ForecasterKind.RIDGE_POOLED, "f2")],
                         ids=["F3", "F2"])
def test_ridge_equals_the_study(study, kind, column):
    manifest, panels, calendar = study
    pool = tuple(manifest["pool"])
    config = VolConfig(symbols=pool, pool=pool, basket=tuple(manifest["basket"]),
                       forecaster={s: {h: kind for h in Horizon} for s in pool})
    end = None
    if not os.environ.get("OKMICH_VOL_FULL_PARITY"):
        end = pd.Timestamp(manifest["anchors"][4]) - pd.Timedelta(hours=1)
    wf = VolEngine(config).walk_forward(panels, START, end, next_bars=NextBars.PANEL, calendar=calendar)
    frame = wf.forecasts.frame
    assert not wf.forecasts.failed and (frame["model"] == str(kind)).all()
    worst = 0.0
    for s in pool:
        for hz in ("h1", "h4", "day"):
            ref = pd.read_parquet(FIXTURES / "forecasts" / f"{s}_{hz}.parquet")
            got = frame[(frame["symbol"] == s) & (frame["horizon"] == hz)].set_index("bar")["variance"]
            ref = ref[np.isfinite(ref["v"]) & ref[column].notna()].reindex(got.index).dropna(subset=[column])
            assert len(ref) > 0.9 * len(got), (s, hz)
            worst = max(worst, float(np.abs(got.reindex(ref.index) / ref[column] - 1).max()))
    assert worst <= 1e-9, worst
