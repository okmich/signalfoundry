"""F1 and the engine: parity with the study (gate 1, PANEL mode), causality (gate 2), live = walk-forward (gate 3),
state round trip (gate 4), config validation."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from okmich_quant_ml.volatility import ForecasterKind, Horizon, NextBars, VolConfig, VolEngine, VolState, due_anchor

from .conftest import FIXTURES, NY, needs_fixtures

START = pd.Timestamp("2025-03-03", tz=NY)
COMPARED = ["variance", "expected", "rv_star", "surprise"]


def _wf(panels: dict, end: pd.Timestamp | None = None) -> pd.DataFrame:
    engine = VolEngine(VolConfig(symbols=tuple(panels)))
    return engine.walk_forward(panels, START, end).forecasts.frame.set_index(["symbol", "bar", "horizon"]).sort_index()


@needs_fixtures("manifest.json")
def test_f1_equals_the_study_on_all_25_symbols():
    pool = json.loads((FIXTURES / "manifest.json").read_text())["pool"]
    panels = {s: pd.read_parquet(FIXTURES / "panels" / f"{s}.parquet") for s in pool}
    engine = VolEngine(VolConfig(symbols=tuple(pool)))
    frame = engine.walk_forward(panels, START, next_bars=NextBars.PANEL).forecasts.frame
    worst = 0.0
    for s in pool:
        for hz in ("h1", "h4", "day"):
            ref = pd.read_parquet(FIXTURES / "forecasts" / f"{s}_{hz}.parquet")
            ref = ref[np.isfinite(ref["v"])]
            got = frame[(frame["symbol"] == s) & (frame["horizon"] == hz)].set_index("bar").reindex(ref.index)
            assert got["variance"].notna().all(), (s, hz)
            worst = max(worst, float(np.abs(got["variance"] / ref["f1"] - 1).max()))
            np.testing.assert_allclose(got["realised"], ref["v"], rtol=1e-12)
    assert worst <= 1e-10, worst


def test_prefix_invariance(synthetic_panels):
    full = _wf(synthetic_panels)
    cut_at = pd.Timestamp("2025-05-14 10:00", tz="UTC")
    cut = _wf({s: p[p.index <= cut_at] for s, p in synthetic_panels.items()})
    common = cut.index.intersection(full.index)
    assert len(common) > 1000
    pd.testing.assert_frame_equal(cut.loc[common, COMPARED], full.loc[common, COMPARED], rtol=1e-12, atol=0)


def test_future_perturbation_leaves_the_past_unchanged(synthetic_panels):
    t = pd.Timestamp("2025-05-14 10:00", tz="UTC")
    changed = {}
    for s, p in synthetic_panels.items():
        q = p.copy()
        later = q.index > t
        q.loc[later, "rv"] = q.loc[later, "rv"] * 7.0
        q.loc[later, "close"] = q.loc[later, "close"] * 1.3
        changed[s] = q
    base, moved = _wf(synthetic_panels), _wf(changed)
    past = base.index[base.index.get_level_values("bar") <= t]
    pd.testing.assert_frame_equal(moved.loc[past, COMPARED], base.loc[past, COMPARED], rtol=1e-12, atol=0)


def test_live_equals_walk_forward(synthetic_panels, tmp_path):
    wf = _wf(synthetic_panels)
    config = VolConfig(symbols=tuple(synthetic_panels))
    for t in pd.DatetimeIndex(["2025-03-03 06:00", "2025-04-02 14:00", "2025-05-30 21:00"], tz="UTC"):
        live_panels = {s: p[p.index <= t] for s, p in synthetic_panels.items()}
        engine = VolEngine(config).fit(live_panels, as_of=due_anchor(t))
        engine.save(tmp_path)
        engine = VolEngine.load(config, tmp_path)               # gate 4 on the way: the live path reads a saved state
        live = engine.forecast(live_panels).frame.set_index(["symbol", "bar", "horizon"]).sort_index()
        assert len(live) == 2 * 3
        pd.testing.assert_frame_equal(live[COMPARED], wf.loc[live.index, COMPARED], rtol=1e-12, atol=0)


def test_state_round_trip_is_exact(synthetic_panels, tmp_path):
    config = VolConfig(symbols=tuple(synthetic_panels))
    engine = VolEngine(config).fit(synthetic_panels, as_of=pd.Timestamp("2025-04-28", tz=NY).tz_convert("UTC"))
    path = engine.save(tmp_path)
    assert not list(path.glob("*.pkl"))
    loaded = VolState.load(path)
    for s, f in engine.state.fits.items():
        g = loaded.fits[s]
        np.testing.assert_array_equal(f.profile.slot_mean, g.profile.slot_mean)
        assert f.floor_star == g.floor_star
        for hz in Horizon:
            np.testing.assert_array_equal(f.har[hz].beta, g.har[hz].beta)
            assert f.har[hz].smear == g.har[hz].smear


def test_config_validation():
    with pytest.raises(ValueError):
        VolConfig(symbols=("NOPE",))
    with pytest.raises(NotImplementedError):
        VolConfig(symbols=("EURUSD",), forecaster={"EURUSD": {Horizon.H1: ForecasterKind.RIDGE_POOLED}})
    config = VolConfig(symbols=("EURUSD",))
    assert config.forecaster["EURUSD"][Horizon.DAY] is ForecasterKind.HAR_SEASONAL
    with pytest.raises(TypeError):
        config.forecaster["EURUSD"] = {}
