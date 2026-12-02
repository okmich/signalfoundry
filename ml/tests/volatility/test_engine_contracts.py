"""The engine's time and state contracts: closed bars only, one state-activation rule for live and walk-forward, state
age and config checks, surprise from the emitted forecast, scoring on the forecast's own bars, closures, the strategy
join, failure paths, read-only fits and atomic snapshots."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from okmich_quant_ml.volatility import (FXPIG_INSTRUMENTS, Horizon, Instrument, MarketCalendar, NextBars, PanelError,
                                        StaleDataError,
                                        StaleStateError, StateMismatchError, VolConfig, VolEngine, VolState,
                                        due_anchor, hourly_panel, saved_states, schedule_grid)
from okmich_quant_ml.volatility.schedule import previous_anchor
from okmich_quant_ml.volatility import state as state_module

from .conftest import NY, synthetic_five_minute

START = pd.Timestamp("2025-03-03", tz=NY)
ANCHOR = pd.Timestamp("2025-03-31", tz=NY).tz_convert("UTC")          # a refit inside the synthetic history
COMPARED = ["variance", "expected", "rv_star", "surprise", "next_bar"]
H = pd.Timedelta(hours=1)


def _wf(panels: dict, mode: NextBars | None = None, closures: dict | None = None) -> pd.DataFrame:
    engine = VolEngine(VolConfig(symbols=tuple(panels)))
    frame = engine.walk_forward(panels, START, next_bars=mode, calendar=MarketCalendar(closures or {})).forecasts.frame
    return frame.set_index(["symbol", "bar", "horizon"]).sort_index()


def _last_closed(panel: pd.DataFrame, at: pd.Timestamp) -> pd.Timestamp:
    return panel.index[panel.index <= at - H][-1]


def test_live_equals_walk_forward_across_a_refit(synthetic_panels, tmp_path):
    """A live loop that refits when due, saves and reloads, given full history or bars still forming, equals
    walk-forward on every bar, including the bar that closes at the anchor (still the earlier state's)."""
    wf = _wf(synthetic_panels)
    config = VolConfig(symbols=tuple(synthetic_panels))
    engine, last = VolEngine(config), None
    times = [pd.Timestamp("2025-03-28 15:20", tz="UTC")] + [ANCHOR + k * pd.Timedelta(minutes=30) for k in range(6)]
    times += [pd.Timestamp("2025-04-15 08:30", tz="UTC"), pd.Timestamp("2025-05-30 21:00", tz="UTC")]
    for at in times:
        if (a := engine.due_anchor(at)) is not None:
            engine = engine.fit(synthetic_panels, as_of=a)
            engine.save(tmp_path)
            engine = VolEngine.load(config, tmp_path)
        forming = {s: p[p.index < at] for s, p in synthetic_panels.items()}
        issued = engine.forecast(synthetic_panels, at=at, emitted=last)
        for panels in (synthetic_panels, forming):
            live = engine.forecast(panels, at=at, emitted=last).frame
            assert "realised" not in live.columns
            assert (live["available_at"] <= at).all()
            for s, p in synthetic_panels.items():
                assert (live.loc[live["symbol"] == s, "bar"] == _last_closed(p, at)).all()
            live = live.set_index(["symbol", "bar", "horizon"]).sort_index()
            assert len(live) == 2 * 3 and live["surprise"].notna().all()
            pd.testing.assert_frame_equal(live[COMPARED], wf.loc[live.index, COMPARED], rtol=1e-12, atol=0)
        last = issued


def test_forecast_reads_only_closed_bars(synthetic_panels):
    engine = VolEngine(VolConfig(symbols=("EURUSD",))).fit(synthetic_panels, as_of=ANCHOR)
    at = pd.Timestamp("2025-04-15 08:30", tz="UTC")
    frame = engine.forecast(synthetic_panels, at=at).frame
    assert (frame["bar"] == pd.Timestamp("2025-04-15 07:00", tz="UTC")).all()
    assert (frame["available_at"] == pd.Timestamp("2025-04-15 08:00", tz="UTC")).all()


def test_fit_reads_only_bars_closed_by_as_of(synthetic_panels):
    """A fit inside an hour does not read the bar still forming: changing it (and everything later) changes nothing."""
    config = VolConfig(symbols=("EURUSD",))
    as_of = pd.Timestamp("2025-04-15 08:59", tz="UTC")
    panel = synthetic_panels["EURUSD"]
    moved = panel.copy()
    moved.loc[moved.index >= as_of.floor("h"), "rv"] *= 50.0
    base = VolEngine(config).fit({"EURUSD": panel}, as_of=as_of).state.fits["EURUSD"]
    other = VolEngine(config).fit({"EURUSD": moved}, as_of=as_of).state.fits["EURUSD"]
    for hz in Horizon:
        np.testing.assert_array_equal(base.har[hz].beta, other.har[hz].beta)
    np.testing.assert_array_equal(base.profile.slot_mean, other.profile.slot_mean)


def test_a_state_never_forecasts_a_bar_before_its_anchor(synthetic_panels):
    engine = VolEngine(VolConfig(symbols=("EURUSD",))).fit(synthetic_panels, as_of=ANCHOR)
    with pytest.raises(StateMismatchError):
        engine.forecast(synthetic_panels, at=ANCHOR - pd.Timedelta(days=1))
    with pytest.raises(StateMismatchError):                 # the bar closing at the anchor needs the earlier state
        engine.forecast(synthetic_panels, at=ANCHOR + pd.Timedelta(minutes=30))
    engine.forecast(synthetic_panels, at=ANCHOR + pd.Timedelta(minutes=90))


def test_a_state_older_than_56_days_raises(synthetic_panels):
    engine = VolEngine(VolConfig(symbols=("EURUSD",))).fit(synthetic_panels, as_of=ANCHOR)
    engine.forecast(synthetic_panels, at=ANCHOR + pd.Timedelta(days=55))
    with pytest.raises(StaleStateError):
        engine.forecast(synthetic_panels, at=ANCHOR + pd.Timedelta(days=57))


def test_a_state_only_attaches_to_its_own_config(synthetic_panels, tmp_path):
    config = VolConfig(symbols=("EURUSD",))
    VolEngine(config).fit(synthetic_panels, as_of=ANCHOR).save(tmp_path)
    masked = Instrument("EURUSD", FXPIG_INSTRUMENTS["EURUSD"].asset_class, FXPIG_INSTRUMENTS["EURUSD"].point,
                        frozenset({(False, 3), (True, 3)}))
    other = VolConfig(symbols=("EURUSD",), instruments={"EURUSD": masked})
    assert masked.bars_per_day == 22 and other.digest() != config.digest()
    with pytest.raises(StateMismatchError):
        VolEngine.load(other, tmp_path)
    with pytest.raises(StateMismatchError):
        VolEngine.load(VolConfig(symbols=("EURUSD",), horizons=(Horizon.H1,)), tmp_path)
    assert VolEngine.load(config, tmp_path).state.fits["EURUSD"].instrument == FXPIG_INSTRUMENTS["EURUSD"]


def test_surprise_divides_by_the_forecast_actually_emitted(synthetic_panels):
    wf = _wf(synthetic_panels).xs("h1", level="horizon")
    for s, panel in synthetic_panels.items():
        f = wf.loc[s]
        rv = panel["rv"].reindex(f.index)
        prev = f["variance"].shift(1)
        ok = f["surprise"].notna()
        assert ok.iloc[0]                                    # seeded from the refit before the run's first anchor
        ok.iloc[0] = False
        np.testing.assert_allclose(f.loc[ok, "surprise"], rv[ok] / prev[ok], rtol=1e-12)
        first_new = f.index[f.index >= ANCHOR][0]           # the first bar after the refit
        assert f.index.get_loc(first_new) > 0 and ok[first_new]
        old_state_bar = f.index[f.index.get_loc(first_new) - 1]
        assert old_state_bar < ANCHOR


@pytest.mark.parametrize("first", [START.tz_convert("UTC"), ANCHOR], ids=["no-dst-gap", "dst-change-in-gap"])
def test_walk_forward_seeds_the_first_bar_as_live_does(synthetic_panels, first):
    """The run's first bar: live, holding the refit before the first anchor, divides by that refit's forecast for the
    bar before; walk-forward fits that refit too and agrees, also when a DST change lies between the two anchors."""
    config = VolConfig(symbols=tuple(synthetic_panels))
    wf = VolEngine(config).walk_forward(synthetic_panels, first).forecasts.frame.set_index(["symbol", "bar", "horizon"])
    assert previous_anchor(ANCHOR) == START.tz_convert("UTC")   # 28 days back across the DST change, midnight NY
    engine = VolEngine(config).fit(synthetic_panels, as_of=previous_anchor(first))
    engine = engine.fit(synthetic_panels, as_of=first)
    for s, p in synthetic_panels.items():
        bar = p.index[p.index >= first][0]
        live = engine.forecast(synthetic_panels, at=bar + H).frame
        row = live[(live["symbol"] == s) & (live["horizon"] == "h1")].iloc[0]
        assert row["bar"] == bar and np.isfinite(row["surprise"])
        assert row["surprise"] == pytest.approx(wf.loc[(s, bar, "h1"), "surprise"], rel=1e-12)


def test_a_closure_learned_later_cannot_rewrite_the_issued_forecast(synthetic_panels):
    """b1 never trades and the caller learns of the closure only afterwards. The forecast issued at b0 was for b1, so
    b2 has no surprise; recomputing with the late closure would wrongly score it against b2."""
    engine = VolEngine(VolConfig(symbols=("EURUSD",))).fit(synthetic_panels, as_of=ANCHOR)
    b0 = pd.Timestamp("2025-04-15 10:00", tz="UTC")
    b1, b2 = b0 + H, b0 + 2 * H

    def h1(result):
        return result.frame[result.frame["horizon"] == "h1"].iloc[0]

    issued = engine.forecast(synthetic_panels, at=b1)                  # at b0's close
    assert h1(issued)["bar"] == b0 and h1(issued)["next_bar"] == b1
    halted = {"EURUSD": synthetic_panels["EURUSD"].drop(b1)}
    late = {"EURUSD": pd.DataFrame({"start": [b1], "end": [b2]})}
    logged = engine.forecast(halted, at=b2 + H, calendar=MarketCalendar(late), emitted=issued)
    recomputed = engine.forecast(halted, at=b2 + H, calendar=MarketCalendar(late))
    assert h1(logged)["bar"] == b2 and np.isnan(h1(logged)["surprise"])
    assert np.isfinite(h1(recomputed)["surprise"])
    same = engine.forecast(synthetic_panels, at=b2, emitted=issued)   # schedule unchanged: log = recomputation
    assert h1(same)["surprise"] == pytest.approx(h1(engine.forecast(synthetic_panels, at=b2))["surprise"], rel=1e-15)


def test_scoring_uses_the_bars_the_forecast_covers(synthetic_panels):
    """Drop the scheduled 15:00 bar: under SCHEDULE the 14:00 one-step forecast was for 15:00, so it has no outcome and
    16:00 has no surprise; under PANEL (the study) both refer to the next kept row."""
    gap = pd.Timestamp("2025-04-15 15:00", tz="UTC")
    panels = {s: (p.drop(gap) if s == "EURUSD" else p) for s, p in synthetic_panels.items()}
    sched, panel_mode = _wf(panels), _wf(panels, NextBars.PANEL)
    before, after = gap - H, gap + H
    assert np.isnan(sched.loc[("EURUSD", before, "h1"), "realised"])
    for k in range(1, 5):
        assert np.isnan(sched.loc[("EURUSD", gap - k * H, "h4"), "realised"])
    assert np.isnan(sched.loc[("EURUSD", after, "h1"), "surprise"])
    assert panel_mode.loc[("EURUSD", before, "h1"), "realised"] == panels["EURUSD"].loc[after, "rv"]
    assert np.isfinite(panel_mode.loc[("EURUSD", after, "h1"), "surprise"])


def test_closures_leave_the_schedule():
    inst = FXPIG_INSTRUMENTS["EURUSD"]
    t = pd.Timestamp("2025-04-15 10:00", tz="UTC")
    span = (t - pd.Timedelta(days=1), t + pd.Timedelta(days=2))
    full = schedule_grid(inst, *span)

    def closed(a, b):
        return pd.DataFrame({"start": [a], "end": [b]})

    day = schedule_grid(inst, *span, closures=closed(t, t + pd.Timedelta(days=1)))
    assert len(full) - len(day) == 24 - 1 and t not in day and t + pd.Timedelta(days=1) in day
    assert t in schedule_grid(inst, *span, closures=closed(t, t + pd.Timedelta(minutes=10)))       # 50 min open
    assert t not in schedule_grid(inst, *span, closures=closed(t, t + pd.Timedelta(minutes=11)))   # 49 min open


def test_overlapping_closures_count_each_minute_once():
    inst = FXPIG_INSTRUMENTS["EURUSD"]
    t = pd.Timestamp("2025-04-15 10:00", tz="UTC")
    span = (t - pd.Timedelta(days=1), t + pd.Timedelta(days=1))
    m = pd.Timedelta(minutes=1)

    def grid(*windows):
        return schedule_grid(inst, *span, closures=pd.DataFrame(windows, columns=["start", "end"]))

    assert t in grid((t, t + 10 * m), (t, t + 10 * m))                           # the same 10 minutes listed twice
    assert t in grid((t + 4 * m, t + 10 * m), (t, t + 6 * m))                    # overlapping, unsorted: 10 minutes
    assert t not in grid((t, t + 6 * m), (t + 5 * m, t + 11 * m))                # overlapping: 11 minutes
    assert t not in grid((t, t + 5 * m), (t + 5 * m, t + 11 * m))                # touching: 11 minutes


def test_closures_move_the_forecast_and_live_equals_walk_forward(synthetic_panels, tmp_path):
    t = pd.Timestamp("2025-04-15 10:00", tz="UTC")
    closures = {"EURUSD": pd.DataFrame({"start": [t], "end": [t + pd.Timedelta(hours=6)]})}
    plain, shut = _wf(synthetic_panels), _wf(synthetic_panels, closures=closures)
    origin = ("EURUSD", t - pd.Timedelta(hours=2), "h4")
    assert shut.loc[origin, "variance"] != plain.loc[origin, "variance"]
    engine = VolEngine(VolConfig(symbols=tuple(synthetic_panels))).fit(synthetic_panels, as_of=ANCHOR)
    at = t - H
    live = engine.forecast(synthetic_panels, at=at, calendar=MarketCalendar(closures)).frame.set_index(["symbol", "bar",
                                                                                                 "horizon"])
    pd.testing.assert_frame_equal(live[COMPARED].sort_index(), shut.loc[live.index, COMPARED].sort_index(), rtol=1e-12,
                                  atol=0)


def test_features_join_as_of_by_symbol(synthetic_panels):
    feats = VolEngine(VolConfig(symbols=tuple(synthetic_panels))).walk_forward(synthetic_panels, START) \
        .forecasts.features()
    assert feats.index.is_monotonic_increasing
    at = pd.Timestamp("2025-04-15 08:30", tz="UTC")
    strategy = pd.DataFrame({"symbol": ["BTCUSDT", "EURUSD"], "signal": [1.0, -1.0]}, index=pd.DatetimeIndex([at, at]))
    joined = pd.merge_asof(strategy, feats, left_index=True, right_index=True, by="symbol")
    for s in ("BTCUSDT", "EURUSD"):
        expected = feats[(feats["symbol"] == s) & (feats.index == at - pd.Timedelta(minutes=30))]["var_h1"].iloc[0]
        assert joined.loc[joined["symbol"] == s, "var_h1"].iloc[0] == expected


def test_data_failure_paths(synthetic_panels):
    inst = FXPIG_INSTRUMENTS["EURUSD"]
    five = synthetic_five_minute("2025-01-06", "2025-01-08")
    micro = five.set_axis(five.index.as_unit("us"))
    pd.testing.assert_frame_equal(hourly_panel(micro, inst), hourly_panel(five, inst))
    with pytest.raises(PanelError):                          # five valid bars, no hour kept
        hourly_panel(five.iloc[:5], inst)
    long = synthetic_five_minute("2024-01-01", "2025-04-01", seed=3)
    flat = long.assign(open=1.1, high=1.1, low=1.1, close=1.1)
    flat.iloc[::997, flat.columns.get_loc("close")] = 1.1001
    with pytest.raises(PanelError):
        VolEngine(VolConfig(symbols=("EURUSD",))).fit({"EURUSD": hourly_panel(flat, inst)}, as_of=ANCHOR)
    short = {s: p[p.index >= START - pd.Timedelta(days=14)] for s, p in synthetic_panels.items()}
    with pytest.raises(PanelError):
        VolEngine(VolConfig(symbols=tuple(short))).walk_forward(short, START, START + pd.Timedelta(days=20))


def test_a_symbol_that_cannot_be_fitted_never_stops_the_others(synthetic_panels, tmp_path):
    """BTCUSDT has 10 days of bars and GBPUSD no panel: the refit fits EURUSD and records why it skipped the other two;
    the reasons survive a save, and a forecast returns EURUSD with each other symbol's error in ``failed``."""
    config = VolConfig(symbols=("EURUSD", "BTCUSDT", "GBPUSD"))
    btc = synthetic_panels["BTCUSDT"]
    panels = {"EURUSD": synthetic_panels["EURUSD"], "BTCUSDT": btc[btc.index >= ANCHOR - pd.Timedelta(days=10)]}
    engine = VolEngine(config).fit(panels, as_of=ANCHOR)
    assert set(engine.state.fits) == {"EURUSD"}
    assert engine.state.skipped == {"BTCUSDT": "under 4 weeks of training bars", "GBPUSD": "no panel"}
    engine.save(tmp_path)
    assert VolEngine.load(config, tmp_path).state.skipped == engine.state.skipped
    result = engine.forecast(panels, at=pd.Timestamp("2025-04-15 08:30", tz="UTC"))
    assert set(result.frame["symbol"]) == {"EURUSD"} and set(result.failed) == {"BTCUSDT", "GBPUSD"}
    assert isinstance(result.failed["BTCUSDT"], PanelError) and "under 4 weeks" in str(result.failed["BTCUSDT"])
    assert "no panel" in str(result.failed["GBPUSD"])
    with pytest.raises(PanelError, match="no symbol can be fitted"):
        VolEngine(VolConfig(symbols=("BTCUSDT", "GBPUSD"))).fit(panels, as_of=ANCHOR)


def test_flat_prices_skip_only_that_symbol():
    inst = FXPIG_INSTRUMENTS["EURUSD"]
    long = synthetic_five_minute("2024-01-01", "2025-04-01", seed=3)
    flat = long.assign(open=1.1, high=1.1, low=1.1, close=1.1)
    flat.iloc[::997, flat.columns.get_loc("close")] = 1.1001
    panels = {"EURUSD": hourly_panel(flat, inst), "GBPUSD": hourly_panel(long, FXPIG_INSTRUMENTS["GBPUSD"])}
    state = VolEngine(VolConfig(symbols=("EURUSD", "GBPUSD"))).fit(panels, as_of=ANCHOR).state
    assert set(state.fits) == {"GBPUSD"} and "flat" in state.skipped["EURUSD"]


def test_a_stopped_feed_fails_only_its_symbol(synthetic_panels):
    engine = VolEngine(VolConfig(symbols=tuple(synthetic_panels))).fit(synthetic_panels, as_of=ANCHOR)
    tuesday = pd.Timestamp("2025-04-15 08:30", tz="UTC")
    fx = synthetic_panels["EURUSD"]
    panels = {**synthetic_panels, "EURUSD": fx[fx.index < tuesday - pd.Timedelta(hours=6)]}
    result = engine.forecast(panels, at=tuesday)
    assert set(result.frame["symbol"]) == {"BTCUSDT"} and isinstance(result.failed["EURUSD"], StaleDataError)
    assert not engine.forecast(synthetic_panels, at=tuesday).failed


def test_walk_forward_names_a_symbol_it_never_forecast(synthetic_panels):
    btc = synthetic_panels["BTCUSDT"]
    panels = {"EURUSD": synthetic_panels["EURUSD"], "BTCUSDT": btc[btc.index >= pd.Timestamp("2025-05-20", tz="UTC")]}
    wf = VolEngine(VolConfig(symbols=tuple(panels))).walk_forward(panels, START, pd.Timestamp("2025-06-01", tz="UTC"))
    assert set(wf.forecasts.frame["symbol"]) == {"EURUSD"} and "under 4 weeks" in str(wf.forecasts.failed["BTCUSDT"])


def test_walk_forward_continues_past_a_missing_or_empty_panel(synthetic_panels):
    panels = {"EURUSD": synthetic_panels["EURUSD"], "BTCUSDT": synthetic_panels["BTCUSDT"].iloc[:0]}
    wf = VolEngine(VolConfig(symbols=("EURUSD", "BTCUSDT", "GBPUSD"))).walk_forward(panels, START,
                                                                                    START + pd.Timedelta(days=40))
    assert set(wf.forecasts.frame["symbol"]) == {"EURUSD"}
    assert "empty" in str(wf.forecasts.failed["BTCUSDT"]) and "no panel" in str(wf.forecasts.failed["GBPUSD"])
    with pytest.raises(PanelError, match="no usable panel"):
        VolEngine(VolConfig(symbols=("BTCUSDT", "GBPUSD"))).walk_forward(panels, START)


@pytest.mark.parametrize("order", ["earlier first", "due first"])
def test_save_writes_the_previous_state_a_fit_made(synthetic_panels, tmp_path, order):
    """A first start fits the anchor before the due one too; one save then writes both, so after a restart the bar that
    closes at the anchor is still forecast. A re-save writes only the held state."""
    config, start = VolConfig(symbols=("EURUSD",)), START.tz_convert("UTC")
    engine = VolEngine(config)
    for a in ((start, ANCHOR) if order == "earlier first" else (ANCHOR, start)):
        engine = engine.fit(synthetic_panels, as_of=a)
    engine.save(tmp_path)
    assert [p.name for p in saved_states(tmp_path)] == ["20250303T0500Z", "20250331T0400Z"]
    loaded = VolEngine.load(config, tmp_path)
    assert loaded.previous.anchor == start
    assert not loaded.forecast(synthetic_panels, at=ANCHOR + pd.Timedelta(minutes=30)).failed
    engine.save(tmp_path)
    assert [p.name for p in saved_states(tmp_path)] == ["20250303T0500Z", "20250331T0400Z.1"]
    assert [p.name for p in saved_states(tmp_path / "none")] == []


def test_fit_keeps_the_two_latest_anchors(synthetic_panels):
    """A fit after the held state demotes it; one at a held anchor replaces it; one between the two held anchors
    replaces the previous state; one before both raises."""
    config = VolConfig(symbols=("EURUSD",))
    start, mid = START.tz_convert("UTC"), pd.Timestamp("2025-03-17", tz=NY).tz_convert("UTC")
    engine = VolEngine(config).fit(synthetic_panels, as_of=ANCHOR)
    older = engine.fit(synthetic_panels, as_of=start)                     # backfill: the held state stays live
    assert (older.state.anchor, older.previous.anchor) == (ANCHOR, start)
    assert older.state is engine.state
    between = older.fit(synthetic_panels, as_of=mid)
    assert (between.state.anchor, between.previous.anchor) == (ANCHOR, mid)
    again = older.fit(synthetic_panels, as_of=ANCHOR)                     # a refit of the held anchor
    assert (again.state.anchor, again.previous.anchor) == (ANCHOR, start) and again.state is not older.state
    assert again.state.refit_index == older.state.refit_index
    later = older.fit(synthetic_panels, as_of=ANCHOR + pd.Timedelta(days=28))
    assert (later.state.anchor, later.previous.anchor) == (ANCHOR + pd.Timedelta(days=28), ANCHOR)
    with pytest.raises(ValueError, match="before both held states"):
        older.fit(synthetic_panels, as_of=start - pd.Timedelta(days=28))


def test_fitted_state_is_read_only(synthetic_panels):
    state = VolEngine(VolConfig(symbols=("EURUSD",))).fit(synthetic_panels, as_of=ANCHOR).state
    fit = state.fits["EURUSD"]
    with pytest.raises(ValueError):
        fit.har[Horizon.H1].beta[0] = 1.0
    with pytest.raises(ValueError):
        fit.profile.slot_mean[0, 0] = 1.0
    with pytest.raises(TypeError):
        fit.har[Horizon.H1] = fit.har[Horizon.H4]
    with pytest.raises(TypeError):
        state.fits["EURUSD"] = fit


def test_snapshots_are_atomic_and_partial_ones_are_skipped(synthetic_panels, tmp_path):
    config = VolConfig(symbols=("EURUSD",))
    first = VolEngine(config).fit(synthetic_panels, as_of=START.tz_convert("UTC"))
    first.save(tmp_path)
    second = first.fit(synthetic_panels, as_of=ANCHOR)
    second.save(tmp_path)
    second.save(tmp_path)                                    # a re-save of the same anchor supersedes it
    partial = tmp_path / "20250428T0400Z"                    # an interrupted save of a later anchor
    partial.mkdir()
    (partial / "state.json").write_text("{", encoding="utf-8")
    hidden = tmp_path / ".20250428T0400Z.abc.tmp"
    hidden.mkdir()
    assert [p.name for p in saved_states(tmp_path)] == ["20250303T0500Z", "20250331T0400Z.1"]
    assert not (tmp_path / "20250331T0400Z").exists()        # the superseded version is gone
    loaded = VolEngine.load(config, tmp_path)
    assert loaded.state.anchor == ANCHOR and loaded.previous.anchor == START.tz_convert("UTC")
    at = ANCHOR + pd.Timedelta(minutes=30)                   # forecast with the previous state after a restart
    assert len(loaded.forecast(synthetic_panels, at=at).frame) == 3
    assert due_anchor(at) == ANCHOR


def test_an_interrupted_re_save_never_hides_the_anchor(synthetic_panels, tmp_path, monkeypatch):
    """Interrupt a re-save before its publish and after it: the anchor stays loadable both times, and readers take the
    newest complete version, never a superseded one as the previous state."""
    config = VolConfig(symbols=("EURUSD",))
    first = VolEngine(config).fit(synthetic_panels, as_of=START.tz_convert("UTC"))
    first.save(tmp_path)
    engine = first.fit(synthetic_panels, as_of=ANCHOR)
    engine.save(tmp_path)

    def fail(*args, **kwargs):
        raise RuntimeError("interrupted")

    with monkeypatch.context() as m:                         # before the publish
        m.setattr(state_module.Path, "rename", fail)
        with pytest.raises(RuntimeError):
            engine.save(tmp_path)
    assert [p.name for p in saved_states(tmp_path)] == ["20250303T0500Z", "20250331T0400Z"]
    with monkeypatch.context() as m:                         # after the publish, before the cleanup
        m.setattr(state_module.shutil, "rmtree", fail)
        with pytest.raises(RuntimeError):
            engine.save(tmp_path)
    assert (tmp_path / "20250331T0400Z").exists() and (tmp_path / "20250331T0400Z.1").exists()
    assert [p.name for p in saved_states(tmp_path)] == ["20250303T0500Z", "20250331T0400Z.1"]
    loaded = VolEngine.load(config, tmp_path)
    assert loaded.state.anchor == ANCHOR and loaded.previous.anchor == START.tz_convert("UTC")
    engine.save(tmp_path)                                    # the next save clears both earlier versions
    assert [p.name for p in tmp_path.iterdir() if not p.name.startswith(".")] == ["20250303T0500Z",
                                                                                   "20250331T0400Z.2"]
    np.testing.assert_array_equal(VolState.load(tmp_path / "20250331T0400Z.2").fits["EURUSD"].har[Horizon.H1].beta,
                                  engine.state.fits["EURUSD"].har[Horizon.H1].beta)


def test_an_anchor_survives_an_interruption_at_every_step_of_a_re_save(synthetic_panels, tmp_path, monkeypatch):
    """Fail the k-th filesystem rename or removal of a re-save, for every k: the anchor is loadable after each."""
    engine = VolEngine(VolConfig(symbols=("EURUSD",))).fit(synthetic_panels, as_of=ANCHOR)
    engine.save(tmp_path)
    real_rename, real_rmtree = state_module.Path.rename, state_module.shutil.rmtree
    for k in range(1, 6):
        calls = {"n": 0}

        def step(real):
            def wrapped(*args, **kwargs):
                calls["n"] += 1
                if calls["n"] == k:
                    raise RuntimeError("interrupted")
                return real(*args, **kwargs)
            return wrapped

        with monkeypatch.context() as m:
            m.setattr(state_module.Path, "rename", step(real_rename))
            m.setattr(state_module.shutil, "rmtree", step(real_rmtree))
            try:
                engine.save(tmp_path)
            except RuntimeError:
                pass
        assert [VolState.load(p).anchor for p in saved_states(tmp_path)] == [ANCHOR], k


# -- the user's review of step 3 --------------------------------------------------------------------------------------
def test_a_malformed_panel_fails_only_its_symbol(synthetic_panels):
    config = VolConfig(symbols=tuple(synthetic_panels))
    broken = {**synthetic_panels, "EURUSD": synthetic_panels["EURUSD"].drop(columns=["rv"])}
    engine = VolEngine(config).fit(broken, as_of=ANCHOR)
    assert "lacks" in engine.state.skipped["EURUSD"] and "BTCUSDT" in engine.state.fits
    engine = VolEngine(config).fit(synthetic_panels, as_of=ANCHOR)
    result = engine.forecast(broken, at=pd.Timestamp("2025-04-15 08:30", tz="UTC"))
    assert set(result.frame["symbol"]) == {"BTCUSDT"} and "lacks" in str(result.failed["EURUSD"])


def test_a_forecast_without_enough_history_is_a_failure_not_a_nan_row(synthetic_panels):
    engine = VolEngine(VolConfig(symbols=tuple(synthetic_panels))).fit(synthetic_panels, as_of=ANCHOR)
    at = pd.Timestamp("2025-04-15 08:30", tz="UTC")
    fx = synthetic_panels["EURUSD"]
    thin = {**synthetic_panels, "EURUSD": fx[(fx.index >= at - 3 * H) & (fx.index < at)]}
    result = engine.forecast(thin, at=at)
    assert set(result.frame["symbol"]) == {"BTCUSDT"} and "not finite" in str(result.failed["EURUSD"])
    assert np.isfinite(result.frame["variance"]).all()


def test_a_long_closure_moves_the_bars_a_forecast_covers(synthetic_panels):
    """A 20-day closure starts after the bar: the schedule reaches past it, so the forecast covers the bars after the
    reopening instead of running out."""
    engine = VolEngine(VolConfig(symbols=("EURUSD",))).fit(synthetic_panels, as_of=ANCHOR)
    at = pd.Timestamp("2025-04-15 08:30", tz="UTC")
    closed = pd.DataFrame({"start": [at], "end": [at + pd.Timedelta(days=20)]})
    frame = engine.forecast(synthetic_panels, at=at, calendar=MarketCalendar({"EURUSD": closed})).frame
    assert np.isfinite(frame["variance"]).all()
    assert (frame["next_bar"] >= at + pd.Timedelta(days=20)).all()


def test_the_state_age_limit_is_two_refit_periods(synthetic_panels):
    config = VolConfig(symbols=("EURUSD",), refit_days=84)
    assert config.max_state_age == pd.Timedelta(days=168) and VolConfig(symbols=("EURUSD",)).max_state_age.days == 56
    engine = VolEngine(config).fit(synthetic_panels, as_of=START.tz_convert("UTC"))
    engine.forecast(synthetic_panels, at=START.tz_convert("UTC") + pd.Timedelta(days=60))   # walk-forward would use it
    with pytest.raises(StaleStateError):
        engine.forecast(synthetic_panels, at=START.tz_convert("UTC") + pd.Timedelta(days=169))


def test_load_lists_again_when_a_concurrent_save_removed_the_version_it_picked(synthetic_panels, tmp_path,
                                                                               monkeypatch):
    config = VolConfig(symbols=("EURUSD",))
    VolEngine(config).fit(synthetic_panels, as_of=ANCHOR).save(tmp_path)
    real, calls = state_module.VolState.load.__func__, {"n": 0}

    def flaky(cls, path):
        calls["n"] += 1
        if calls["n"] == 1:
            raise FileNotFoundError(path)
        return real(cls, path)

    monkeypatch.setattr(state_module.VolState, "load", classmethod(flaky))
    assert VolEngine.load(config, tmp_path).state.anchor == ANCHOR and calls["n"] == 2
