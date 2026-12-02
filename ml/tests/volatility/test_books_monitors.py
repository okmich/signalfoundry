"""The books (V1-V3) and the monitors on synthetic data (CI): the daily book's rule, live ``target`` = walk-forward,
the decision rules, validation, the fixed annual target, the state round trip, the monitors with
a ridge pause and its clear, and the monitors reading the rows the live system kept."""
from __future__ import annotations

import dataclasses
import json

import numpy as np
import pandas as pd
import pytest

from okmich_quant_ml.volatility import (Action, BookConfig, BookKind, Cadence, Monitor, MonitorReport,
                                        PanelError, SpanForecaster, StaleStateError, StateMismatchError, TargetMode,
                                        VolConfig, VolEngine, VolError, VolState)
from okmich_quant_ml.volatility import engine as engine_module
from okmich_quant_ml.volatility.books import BookTargets
from okmich_quant_ml.volatility.monitors import FLAG_COLUMNS

from .conftest import NY
from .test_ridge import ridge_config

START = pd.Timestamp("2025-03-03", tz=NY)
ANCHOR = pd.Timestamp("2025-03-31", tz=NY).tz_convert("UTC")
H = pd.Timedelta(hours=1)
BAND_FX = BookConfig(kind=BookKind.BAND, allow_any_class=True)                 # V2 on EURUSD: reopen hours skipped


def books_config() -> VolConfig:
    return VolConfig(symbols=("EURUSD", "BTCUSDT"), book={"EURUSD": BAND_FX, "BTCUSDT": BookConfig()})


@pytest.fixture(scope="module")
def books_wf(synthetic_panels):
    return VolEngine(books_config()).walk_forward(synthetic_panels, START)


def test_the_daily_book_sizes_at_the_09_new_york_bar(books_wf):
    d = books_wf.decisions[books_wf.decisions["symbol"] == "BTCUSDT"]
    ny = pd.DatetimeIndex(d["bar"]).tz_convert(NY)
    assert len(d) > 50 and (ny.hour == 9).all() and d["trade"].all()
    state = books_wf.states[0]
    tv = state.targets["BTCUSDT"].variance[Cadence.DAILY]
    np.testing.assert_allclose(d["target_w"], np.minimum(np.sqrt(tv / d["forecast"]), 3.0), rtol=1e-12)
    book = books_wf.book[books_wf.book["symbol"] == "BTCUSDT"].set_index("bar")
    after = book["w"].loc[d["bar"].iloc[3] + H]                                # held from the next bar
    assert after == pytest.approx(d["target_w"].iloc[3])
    wk = books_wf.weekly[books_wf.weekly["symbol"] == "BTCUSDT"]
    assert len(wk) > 10 and (wk["q"] > 0).all() and np.isfinite(wk["cost"]).all()


def test_the_band_book_trades_only_outside_the_band_and_never_into_the_reopen(books_wf):
    d = books_wf.decisions[books_wf.decisions["symbol"] == "EURUSD"]
    nxt = (pd.DatetimeIndex(d["bar"]) + H).tz_convert(NY).hour
    assert not np.isin(nxt, (18, 19)).any()                                     # the reopen checks are skipped
    moved = d["trade"].to_numpy()[1:]
    gap = np.abs(np.log(d["target_w"].to_numpy()[1:] / d["held_w"].to_numpy()[1:]))      # the rule vs held before
    assert (gap[moved] > 0.20).all() and (gap[~moved] <= 0.20).all() and 0 < moved.mean() < 0.5
    np.testing.assert_array_equal(d["held_w"].to_numpy()[1:], d["next_w"].to_numpy()[:-1])
    np.testing.assert_array_equal(np.where(d["trade"], d["target_w"], d["held_w"]), d["next_w"])


def test_live_target_equals_walk_forward(synthetic_panels, books_wf, tmp_path):
    """Refit when due, save and reload, decide every hour with the weights held so far (from walk-forward's at the
    start) and bars still forming: the decisions equal walk-forward's."""
    config = books_config()
    ref = books_wf.decisions.set_index(["symbol", "bar"])
    hours = pd.date_range(ANCHOR - pd.Timedelta(days=2), ANCHOR + pd.Timedelta(days=3), freq="h")
    hours += pd.Timedelta(minutes=5)
    before = books_wf.decisions[books_wf.decisions["bar"] < hours[0] - H]
    held = before.groupby("symbol")["next_w"].last().to_dict()
    engine = VolEngine(config)
    compared = 0
    for at in hours:
        if (a := engine.due_anchor(at)) is not None:
            engine = engine.fit(synthetic_panels, as_of=a)
            engine.save(tmp_path)
            engine = VolEngine.load(config, tmp_path)
        if engine.state is None or engine._active(at.floor("h") - H) is None:
            engine = engine.fit(synthetic_panels, as_of=engine_module.previous_anchor(engine.due_anchor(at) or
                                                                                    engine.state.anchor))
        forming = {s: p[p.index < at] for s, p in synthetic_panels.items()}
        dec = engine.target(forming, held, at=at)
        assert not dec.failed
        for row in dec.frame.itertuples():
            if row.trade:
                held[row.symbol] = row.next_w
            if (row.symbol, row.bar) in ref.index:
                want = ref.loc[(row.symbol, row.bar)]
                for col in ("target_w", "held_w", "next_w", "forecast"):         # one table shape, one meaning
                    assert getattr(row, col) == pytest.approx(want[col], rel=1e-12, abs=1e-15), col
                assert row.trade == want["trade"]
                compared += 1
    assert compared > 60


def test_live_weekly_target_equals_walk_forward(synthetic_panels):
    """V1 weekly on the schedule: the week's first decision bar, live and in walk-forward, from the same span forecast
    (the weekly span sums the scheduled bars of the next 7 days)."""
    config = VolConfig(symbols=("EURUSD", "BTCUSDT"), book={"EURUSD": BookConfig(cadence=Cadence.WEEKLY),
                                                            "BTCUSDT": BookConfig(cadence=Cadence.WEEKLY)})
    wf = VolEngine(config).walk_forward(synthetic_panels, START)
    assert not wf.forecasts.failed
    d = wf.decisions.set_index(["symbol", "bar"])
    assert {"EURUSD", "BTCUSDT"} <= set(wf.decisions["symbol"]) and len(d) > 30
    engine = VolEngine(config).fit(synthetic_panels, as_of=START.tz_convert("UTC"))   # σ*² measured here, carried
    engine = engine.fit(synthetic_panels, as_of=ANCHOR)
    monday = pd.Timestamp("2025-04-07 09:00", tz=NY).tz_convert("UTC")              # first decision bar of the week
    dec = engine.target(synthetic_panels, {}, at=monday + H + pd.Timedelta(minutes=5)).frame.set_index("symbol")
    for s in ("EURUSD", "BTCUSDT"):
        assert dec.loc[s, "trade"] and dec.loc[s, "bar"] == monday
        assert dec.loc[s, "forecast"] == pytest.approx(d.loc[(s, monday), "forecast"], rel=1e-12)
        assert dec.loc[s, "target_w"] == pytest.approx(d.loc[(s, monday), "target_w"], rel=1e-12)
    tuesday = engine.target(synthetic_panels, {"BTCUSDT": 0.5}, at=monday + pd.Timedelta(days=1, hours=1, minutes=5))
    assert not tuesday.frame.set_index("symbol").loc["BTCUSDT", "trade"]


def test_target_holds_between_decisions(synthetic_panels):
    engine = VolEngine(books_config()).fit(synthetic_panels, as_of=ANCHOR)
    noon = pd.Timestamp("2025-04-15 16:05", tz="UTC")                               # 12:00 New York closed
    dec = engine.target(synthetic_panels, {"BTCUSDT": 0.7, "EURUSD": 1.0}, at=noon).frame.set_index("symbol")
    assert not dec.loc["BTCUSDT", "trade"] and dec.loc["BTCUSDT", "next_w"] == 0.7
    assert "not a decision bar" in dec.loc["BTCUSDT", "reason"]
    nine = pd.Timestamp("2025-04-15 14:05", tz="UTC")                               # the 09:00 New York bar closed
    dec = engine.target(synthetic_panels, {"BTCUSDT": 0.7}, at=nine).frame.set_index("symbol")
    assert dec.loc["BTCUSDT", "trade"] and dec.loc["BTCUSDT", "next_w"] == dec.loc["BTCUSDT", "target_w"] != 0.7
    near = dec.loc["EURUSD", "target_w"]
    again = engine.target(synthetic_panels, {"EURUSD": near * 1.1}, at=nine).frame.set_index("symbol")
    assert not again.loc["EURUSD", "trade"]                                          # inside the 20% band
    reopen = pd.Timestamp("2025-04-15 21:05", tz="UTC")                              # the next bar opens at 18:00 NY
    late = engine.target(synthetic_panels, {"EURUSD": near * 3}, at=reopen).frame.set_index("symbol")
    assert not late.loc["EURUSD", "trade"] and "reopen" in late.loc["EURUSD", "reason"]


def test_book_configs_are_validated():
    with pytest.raises(ValueError, match="no gain"):
        VolConfig(symbols=("EURUSD",), book=BookConfig(kind=BookKind.BAND))
    with pytest.raises(ValueError, match="in the pool"):
        VolConfig(symbols=("EURUSD",), pool=("GBPUSD",),
                  book=BookConfig(kind=BookKind.BAND, forecaster=SpanForecaster.RIDGE_POOLED, allow_any_class=True))
    with pytest.raises(ValueError, match="cadence must be DAILY"):
        BookConfig(kind=BookKind.BAND, cadence=Cadence.WEEKLY)
    with pytest.raises(ValueError, match="target_annual_vol"):
        BookConfig(target=TargetMode.FIXED_ANNUAL)
    assert VolConfig(symbols=("US500",), book=BookConfig(kind=BookKind.BAND)).book["US500"].kind is BookKind.BAND
    assert not VolConfig(symbols=("EURUSD",), book=None).book
    with pytest.raises(ValueError, match="keyed by symbol"):                         # never silently F1
        VolConfig(symbols=("EURUSD",), forecaster={"h1": "ridge_own"})


def test_a_fixed_annual_target(synthetic_panels):
    config = VolConfig(symbols=("BTCUSDT",), book=BookConfig(target=TargetMode.FIXED_ANNUAL, target_annual_vol=0.4))
    state = VolEngine(config).fit(synthetic_panels, as_of=ANCHOR).state
    assert state.targets["BTCUSDT"].variance[Cadence.DAILY] == pytest.approx(0.16 / 365, rel=0.02)
    assert state.targets["BTCUSDT"].variance[Cadence.WEEKLY] == pytest.approx(0.16 / 52, rel=0.05)


def test_targets_are_measured_once_and_carried(books_wf):
    first = books_wf.states[0].targets["BTCUSDT"]
    assert all(st.targets["BTCUSDT"] == first for st in books_wf.states[1:])
    assert first.measured_at == books_wf.states[0].anchor


def test_book_state_round_trip(synthetic_panels, synthetic_calendar, tmp_path):
    base = ridge_config()
    config = VolConfig(symbols=base.symbols, pool=base.pool, basket=base.basket, forecaster=base.forecaster,
                       book={"EURUSD": BookConfig(kind=BookKind.BAND, forecaster=SpanForecaster.RIDGE_POOLED,
                                                  allow_any_class=True), "BTCUSDT": BookConfig()})
    engine = VolEngine(config).fit(synthetic_panels, as_of=ANCHOR, calendar=synthetic_calendar)
    assert Cadence.DAILY in engine.state.span_ridge and "EURUSD" in engine.state.span_ridge[Cadence.DAILY].smear
    engine.save(tmp_path)
    loaded = VolState.load(next(p for p in tmp_path.iterdir() if p.is_dir()))
    st = engine.state
    assert loaded.targets == st.targets and list(loaded.span_basket) == list(st.span_basket)
    np.testing.assert_array_equal(loaded.span_ridge[Cadence.DAILY].coef, st.span_ridge[Cadence.DAILY].coef)
    np.testing.assert_array_equal(loaded.span["EURUSD"].har[Cadence.DAILY].beta,
                                  st.span["EURUSD"].har[Cadence.DAILY].beta)
    at = pd.Timestamp("2025-04-15 14:05", tz="UTC")
    a = engine.target(synthetic_panels, {}, at=at, calendar=synthetic_calendar).frame
    b = VolEngine.load(config, tmp_path).target(synthetic_panels, {}, at=at, calendar=synthetic_calendar).frame
    pd.testing.assert_frame_equal(a, b)
    assert (a.set_index("symbol").loc["EURUSD", "model"]) == "ridge_pooled"


@pytest.fixture(scope="module")
def ridge_rows_wf(synthetic_panels, synthetic_calendar):
    """Walk-forward forecast rows, the shape live keeps (state_anchor, issued_at, both forecasts), January to mid-June;
    EURUSD and BTCUSDT on a ridge at 1h."""
    wf = VolEngine(ridge_config()).walk_forward(synthetic_panels, pd.Timestamp("2025-01-06", tz=NY),
                                                pd.Timestamp("2025-06-15", tz=NY), calendar=synthetic_calendar)
    return wf.forecasts.frame


def _ridge_at(rows: pd.DataFrame, factor: float, after: pd.Timestamp | None = None) -> pd.DataFrame:
    """The rows with the ridge forecast at ``factor`` x F1's (only on rows of states anchored after ``after``)."""
    out = rows.copy()
    pick = np.ones(len(out), dtype=bool) if after is None else (out["state_anchor"] > after).to_numpy()
    out.loc[pick, "variance_ridge"] = out.loc[pick, "variance_f1"] * factor
    return out


def _ridge_actions(report) -> set:
    return set(report.flags.query("monitor == 'ridge_still_earning'")["action"])


def test_monitors_pause_the_ridge_and_clear_on_a_newer_states_evidence(synthetic_panels, synthetic_calendar,
                                                                        ridge_rows_wf, tmp_path, monkeypatch):
    """Trip on 13 well-covered weeks; still paused while the newer state's forecasts cover under 4 weeks, or score
    worse than F1, or when only two scored rows 12 weeks apart exist; cleared with 4 covered weeks of the newer state
    no worse than F1 and the 13-week ratio back under the limit."""
    monkeypatch.setattr(engine_module, "RIDGE_QLIKE_RATIO", dict.fromkeys(engine_module.RIDGE_QLIKE_RATIO, 1.05))
    config = ridge_config()
    engine = VolEngine(config).fit(synthetic_panels, as_of=ANCHOR, calendar=synthetic_calendar)
    at = pd.Timestamp("2025-04-20 12:00", tz="UTC")
    calm = engine.monitor(synthetic_panels, at=at, calendar=synthetic_calendar, forecasts=_ridge_at(ridge_rows_wf, 1))
    flags = calm.flags.set_index(["symbol", "monitor"])
    assert flags.loc[("EURUSD", str(Monitor.FRESHNESS)), "action"] == str(Action.OK)
    assert _ridge_actions(calm) == {str(Action.OK)} and not calm.paused
    tripped = engine.monitor(synthetic_panels, at=at, calendar=synthetic_calendar,
                             forecasts=_ridge_at(ridge_rows_wf, 2.0))
    assert set(tripped.paused) == {"EURUSD", "BTCUSDT"} and set(tripped.paused.values()) == {ANCHOR}
    paused = engine.apply(tripped)
    rows = paused.forecast(synthetic_panels, at=at, calendar=synthetic_calendar).frame
    ridge_rows = rows[rows["horizon"].isin(["h1", "h4"])]
    assert (ridge_rows["model"] == "har_seasonal").all() and ridge_rows["reason"].str.contains("monitor").all()
    assert (ridge_rows["variance"] == ridge_rows["variance_f1"]).all()
    assert np.isfinite(ridge_rows["variance_ridge"]).all()
    unpaused = engine.forecast(synthetic_panels, at=at, calendar=synthetic_calendar).frame
    np.testing.assert_array_equal(unpaused["variance_ridge"], rows["variance_ridge"])   # still made while paused
    paused.save(tmp_path)
    assert VolEngine.load(config, tmp_path).paused == paused.paused
    later = paused.fit(synthetic_panels, as_of=A2, calendar=synthetic_calendar)
    early = later.monitor(synthetic_panels, at=pd.Timestamp("2025-05-10 12:00", tz="UTC"), calendar=synthetic_calendar,
                          forecasts=_ridge_at(ridge_rows_wf, 1))
    assert set(early.paused) == {"EURUSD", "BTCUSDT"} and _ridge_actions(early) == {str(Action.WAIT)}
    june = pd.Timestamp("2025-06-01 12:00", tz="UTC")
    h1 = ridge_rows_wf[ridge_rows_wf["horizon"] == "h1"]
    two = h1[h1["bar"].isin([h1["bar"].iloc[100], h1["bar"].iloc[100] + pd.Timedelta(weeks=12)])]
    sparse = later.monitor(synthetic_panels, at=june, calendar=synthetic_calendar, forecasts=_ridge_at(two, 1))
    assert set(sparse.paused) == {"EURUSD", "BTCUSDT"} and _ridge_actions(sparse) == {str(Action.WAIT)}
    cleared = later.monitor(synthetic_panels, at=june, calendar=synthetic_calendar,
                            forecasts=_ridge_at(ridge_rows_wf, 1))
    assert not cleared.paused and _ridge_actions(cleared) == {str(Action.CLEARED)}
    monkeypatch.setattr(engine_module, "RIDGE_QLIKE_RATIO", dict.fromkeys(engine_module.RIDGE_QLIKE_RATIO, 10.0))
    worse = later.monitor(synthetic_panels, at=june, calendar=synthetic_calendar,
                          forecasts=_ridge_at(_ridge_at(ridge_rows_wf, 1), 1.3, after=ANCHOR))
    assert set(worse.paused) == {"EURUSD", "BTCUSDT"} and _ridge_actions(worse) == {str(Action.WAIT)}
    unscored = _ridge_at(ridge_rows_wf, 1).assign(next_bar=pd.NaT)                     # no outcome to score
    assert set(later.monitor(synthetic_panels, at=june, calendar=synthetic_calendar,
                             forecasts=unscored).paused) == {"EURUSD", "BTCUSDT"}


def _positions(decisions: pd.DataFrame) -> pd.DataFrame:
    """Every decision row confirmed as filled at its issuance: the weight held from then on (``next_w``)."""
    return pd.DataFrame({"symbol": decisions["symbol"].to_numpy(), "w": decisions["next_w"].to_numpy(),
                         "effective_at": decisions["issued_at"].to_numpy()})


def test_the_monitor_reads_the_rows_the_live_system_kept(synthetic_panels, synthetic_calendar):
    config = ridge_config()
    engine = VolEngine(config).fit(synthetic_panels, as_of=ANCHOR, calendar=synthetic_calendar)
    times = pd.date_range("2025-04-01 00:05", "2025-04-20 00:05", freq="6h", tz="UTC")
    forecasts = pd.concat([engine.forecast(synthetic_panels, at=t, calendar=synthetic_calendar).frame for t in times])
    decisions = pd.concat([engine.target(synthetic_panels, {}, at=t, calendar=synthetic_calendar).frame
                           for t in times])
    report = engine.monitor(synthetic_panels, at=times[-1] + pd.Timedelta(hours=2), calendar=synthetic_calendar,
                            forecasts=forecasts, positions=_positions(decisions))
    ridge = report.flags.query("monitor == 'ridge_still_earning'")
    assert np.isfinite(ridge["value"]).all() and (ridge["action"] == str(Action.WAIT)).all()   # 3 weeks of rows
    assert (report.flags.query("monitor == 'book_on_target'")["action"] == str(Action.WAIT)).all()
    with pytest.raises(ValueError, match="state_anchor"):
        engine.monitor(synthetic_panels, at=times[-1], calendar=synthetic_calendar,
                       forecasts=forecasts.drop(columns=["state_anchor"]))
    with pytest.raises(ValueError, match="effective_at"):
        engine.monitor(synthetic_panels, at=times[-1], positions=_positions(decisions).drop(columns=["effective_at"]))


def test_the_ridge_monitor_scores_the_latest_row_issued_before_its_outcome_closed(synthetic_panels, synthetic_calendar,
                                                                                    ridge_rows_wf):
    """Each bar issued again with a ridge ten times F1's: an hour after the monitor's time (not known then), or two
    hours after its outcome bar opened (after the outcome closed, so its calendar may have been revised since): the
    report is unchanged. Issued again 30 minutes into the outcome bar, before it closed: the latest eligible row is
    scored, so the report moves."""
    engine = VolEngine(ridge_config()).fit(synthetic_panels, as_of=ANCHOR, calendar=synthetic_calendar)
    at = pd.Timestamp("2025-04-20 12:00", tz="UTC")
    rows = ridge_rows_wf[ridge_rows_wf["issued_at"] <= at]
    worse = 10 * rows["variance_f1"]
    future = rows.assign(issued_at=at + H, variance_ridge=worse)
    after = rows.assign(issued_at=rows["next_bar"] + 2 * H, variance_ridge=worse)
    after = after[after["issued_at"] <= at]
    inside = rows.assign(issued_at=rows["next_bar"] + pd.Timedelta(minutes=30), variance_ridge=worse)
    inside = inside[inside["issued_at"] <= at]

    def run(extra: list) -> object:
        return engine.monitor(synthetic_panels, at=at, calendar=synthetic_calendar, forecasts=pd.concat([rows, *extra]))

    base = run([])
    for extra in ([future], [after], [future, after]):
        report = run(extra)
        pd.testing.assert_frame_equal(base.flags, report.flags)
        assert report.paused == base.paused
    ratio = base.flags.query("monitor == 'ridge_still_earning'").set_index("symbol")["value"]
    moved = run([inside]).flags.query("monitor == 'ridge_still_earning'").set_index("symbol")["value"]
    assert np.isfinite(ratio).all() and (moved > 2 * ratio).all()


def test_a_monitor_at_a_past_time_uses_the_state_live_then(synthetic_panels, books_wf, tmp_path):
    """A later state with σ*² four times larger changes nothing at a time before its anchor: freshness, σ*² and q come
    from the state live then. No held state live then raises; a time before the report whose pauses the engine holds is
    refused, also after a save and load; a pause file of the older format loads without a time."""
    config = books_config()
    base = VolEngine(config).fit(synthetic_panels, as_of=START.tz_convert("UTC")).fit(synthetic_panels, as_of=A1)
    later = base.fit(synthetic_panels, as_of=A2).state
    big = {s: BookTargets({c: 4 * v for c, v in t.variance.items()}, t.measured_at) for s, t in later.targets.items()}
    ahead = VolEngine(config, dataclasses.replace(later, targets=big), base.state)
    at = A2 - pd.Timedelta(days=2)
    d = books_wf.decisions
    held = _positions(d[(d["bar"] >= at - pd.Timedelta(weeks=8)) & (d["bar"] < at)])
    want = base.monitor(synthetic_panels, at=at, positions=held)
    got = ahead.monitor(synthetic_panels, at=at, positions=held)
    pd.testing.assert_frame_equal(want.flags, got.flags)
    fresh = got.flags.query("monitor == 'state_freshness'")["value"]
    assert (fresh == (at - A1) / pd.Timedelta(days=1)).all()
    assert np.isfinite(got.flags.query("monitor == 'book_on_target'")["value"]).all()
    with pytest.raises(StateMismatchError):
        ahead.monitor(synthetic_panels, at=A1 - pd.Timedelta(days=1), positions=held)
    applied = ahead.apply(got)
    assert applied.paused_at == at
    with pytest.raises(ValueError, match="pauses"):
        applied.monitor(synthetic_panels, at=at - pd.Timedelta(days=1), positions=held)
    applied.save(tmp_path)
    loaded = VolEngine.load(config, tmp_path)
    assert loaded.paused_at == at and dict(loaded.paused) == dict(applied.paused)
    (tmp_path / "monitor.json").write_text(json.dumps({"EURUSD": A1.isoformat()}), encoding="utf-8")
    old = VolEngine.load(config, tmp_path)
    assert dict(old.paused) == {"EURUSD": A1} and old.paused_at is None


# -- the weekly yardstick, the monitors' history, pauses, the replay, errors and σ*² carrying ------------------------
A1, A2, A3 = (pd.Timestamp(d, tz=NY).tz_convert("UTC") for d in ("2025-03-31", "2025-04-28", "2025-05-26"))


def test_weeks_before_the_first_position_are_not_scored(synthetic_panels):
    """A run that starts before the first refit able to book: the weekly yardstick starts at the first decision (no
    week scored q = 0 with an infinite tracking loss)."""
    wf = VolEngine(books_config()).walk_forward(synthetic_panels, pd.Timestamp("2024-01-29", tz=NY),
                                                pd.Timestamp("2024-03-31", tz=NY))
    first = wf.decisions.groupby("symbol")["bar"].min()
    assert set(wf.weekly["symbol"]) == {"EURUSD", "BTCUSDT"}
    for s, wk in wf.weekly.groupby("symbol"):
        assert (wk["week"] >= first[s]).all() and (wk["q"] > 0).all() and np.isfinite(wk["loss"]).all()


def test_the_book_monitor_scores_only_the_logged_weeks(synthetic_panels, books_wf):
    """Three weeks of confirmed positions are not yet four scored weeks (the monitor waits); eight weeks score from
    the first position on, exactly the walk-forward book's weeks."""
    engine = VolEngine(books_config()).fit(synthetic_panels, as_of=START.tz_convert("UTC"))
    engine = engine.fit(synthetic_panels, as_of=ANCHOR)
    at = pd.Timestamp("2025-04-20 12:00", tz="UTC")
    d = books_wf.decisions
    three = _positions(d[(d["bar"] >= at - pd.Timedelta(weeks=3)) & (d["bar"] < at)])
    book = engine.monitor(synthetic_panels, at=at, positions=three).flags.query("monitor == 'book_on_target'")
    assert len(book) == 2 and (book["action"] == str(Action.WAIT)).all() and book["value"].isna().all()
    eight = d[(d["bar"] >= at - pd.Timedelta(weeks=8)) & (d["bar"] < at)]
    closed = {s: p[p.index <= at - H] for s, p in synthetic_panels.items()}
    weeks = engine._positions_weekly(closed, _positions(eight), at - pd.Timedelta(weeks=13), engine.state)
    first = eight.groupby("symbol")["bar"].min()
    wf_weeks = books_wf.weekly.set_index(["symbol", "week"])
    for s, wk in weeks.groupby("symbol"):
        assert 5 <= len(wk) <= 8 and (wk["week"] >= first[s]).all() and (wk["q"] > 0).all()
        np.testing.assert_allclose(wk["var"].iloc[1:], wf_weeks.loc[s].loc[wk["week"].iloc[1:], "var"], rtol=1e-12)
        pd.testing.assert_index_equal(pd.DatetimeIndex(wk["end"]).rename(None),
                                      pd.DatetimeIndex(wf_weeks.loc[s].loc[wk["week"], "end"]).rename(None))
    book = engine.monitor(synthetic_panels, at=at, positions=_positions(eight)).flags.query(
        "monitor == 'book_on_target'")
    assert np.isfinite(book["value"]).all() and (book["action"] != str(Action.WAIT)).all()


def test_the_book_monitor_scores_the_positions_actually_held(synthetic_panels, books_wf):
    """Fills at half the instructed weights halve q; a position effective after the monitor's time is not counted. A
    fill inside a bar splits it by time: half an hour in holds half the bar at each weight, two changes in one bar
    hold their thirds, and the variance moves continuously with the fill time (minute 59 against 61)."""
    engine = VolEngine(books_config()).fit(synthetic_panels, as_of=START.tz_convert("UTC"))
    engine = engine.fit(synthetic_panels, as_of=ANCHOR)
    at = pd.Timestamp("2025-04-20 12:00", tz="UTC")
    d = books_wf.decisions
    held = _positions(d[(d["bar"] >= at - pd.Timedelta(weeks=8)) & (d["bar"] < at)])

    def q(rows: pd.DataFrame) -> pd.Series:
        flags = engine.monitor(synthetic_panels, at=at, positions=rows).flags
        return flags.query("monitor == 'book_on_target'").set_index("symbol")["value"]

    full = q(held)
    np.testing.assert_allclose(q(held.assign(w=held["w"] / 2)), full / 2, rtol=1e-12)
    pd.testing.assert_series_equal(q(pd.concat([held, held.assign(w=3.0, effective_at=at + pd.Timedelta(minutes=1))])),
                                   full)
    closed = {s: p[p.index <= at - H] for s, p in synthetic_panels.items()}
    btc = closed["BTCUSDT"]
    close = pd.Timestamp("2025-04-08 10:00", tz=NY).tz_convert("UTC")              # the 09:00 bar's close
    k = btc.index.get_loc(close)
    v = btc["rv"].to_numpy() + btc["hole_var"].to_numpy()
    first = at - pd.Timedelta(weeks=12)

    def week_var(changes: list[tuple[pd.Timestamp, float]]) -> pd.Series:
        rows = pd.DataFrame({"symbol": "BTCUSDT", "w": [1.0] + [w for _, w in changes],
                             "effective_at": [first] + [t for t, _ in changes]})
        weeks = engine._positions_weekly(closed, rows, at - pd.Timedelta(weeks=13), engine.state)
        return weeks.set_index("week")["var"]

    on_time = week_var([(close, 2.0)])
    half = on_time - week_var([(close + pd.Timedelta(minutes=30), 2.0)])
    assert (half != 0).sum() == 1 and half.max() == pytest.approx((4.0 - 2.5) * v[k], rel=1e-12)
    two = on_time - week_var([(close + pd.Timedelta(minutes=20), 3.0), (close + pd.Timedelta(minutes=40), 2.0)])
    assert (two != 0).sum() == 1 and two[two != 0].iloc[0] == pytest.approx((4.0 - (1.0 + 9.0 + 4.0) / 3) * v[k],
                                                                             rel=1e-12)
    step = week_var([(close + pd.Timedelta(minutes=59), 2.0)]) - week_var([(close + pd.Timedelta(minutes=61), 2.0)])
    assert (step != 0).sum() == 1                                       # 3/60 of each bar, not a whole bar's 3 v
    assert step[step != 0].iloc[0] == pytest.approx(3.0 / 60 * (v[k] + v[k + 1]), rel=1e-12)


def test_the_book_monitor_waits_on_weeks_the_panel_barely_covers(synthetic_panels, books_wf):
    """Only the 09:00 New York bar kept each day: every week holds a twenty-fourth of its scheduled bars, so no week
    scores and the book monitor waits; on the whole panel it scores."""
    engine = VolEngine(books_config()).fit(synthetic_panels, as_of=START.tz_convert("UTC"))
    engine = engine.fit(synthetic_panels, as_of=ANCHOR)
    at = pd.Timestamp("2025-04-20 12:00", tz="UTC")
    d = books_wf.decisions
    held = _positions(d[(d["bar"] >= at - pd.Timedelta(weeks=8)) & (d["bar"] < at)])
    sparse = {s: p[p.index.tz_convert(NY).hour == 9] for s, p in synthetic_panels.items()}
    thin = engine.monitor(sparse, at=at, positions=held).flags.query("monitor == 'book_on_target'")
    assert (thin["action"] == str(Action.WAIT)).all() and thin["value"].isna().all()
    whole = engine.monitor(synthetic_panels, at=at, positions=held).flags.query("monitor == 'book_on_target'")
    assert np.isfinite(whole["value"]).all()


def test_the_ridge_monitor_waits_for_thirteen_weeks_of_scored_forecasts(synthetic_panels, synthetic_calendar,
                                                                        monkeypatch):
    engine = VolEngine(ridge_config()).fit(synthetic_panels, as_of=ANCHOR, calendar=synthetic_calendar)
    monkeypatch.setattr(engine_module, "RIDGE_QLIKE_RATIO", dict.fromkeys(engine_module.RIDGE_QLIKE_RATIO, 0.0))
    day = pd.date_range("2025-04-14 00:05", "2025-04-15 00:05", freq="h", tz="UTC")       # one day of forecasts
    rows = pd.concat([engine.forecast(synthetic_panels, at=t, calendar=synthetic_calendar).frame for t in day])
    report = engine.monitor(synthetic_panels, at=pd.Timestamp("2025-04-15 03:00", tz="UTC"),
                            calendar=synthetic_calendar, forecasts=rows)
    ridge = report.flags.query("monitor == 'ridge_still_earning'")
    assert len(ridge) == 2 and (ridge["action"] == str(Action.WAIT)).all() and np.isfinite(ridge["value"]).all()
    assert not report.paused                                                    # every ratio is over a 0 threshold


def test_walk_forward_ignores_the_live_pauses(synthetic_panels, synthetic_calendar):
    base = ridge_config()
    config = VolConfig(symbols=base.symbols, pool=base.pool, basket=base.basket, forecaster=base.forecaster,
                       book={"EURUSD": BookConfig(kind=BookKind.BAND, forecaster=SpanForecaster.RIDGE_POOLED,
                                                  allow_any_class=True)})
    engine = VolEngine(config).fit(synthetic_panels, as_of=ANCHOR, calendar=synthetic_calendar)
    paused = engine.apply(MonitorReport(pd.DataFrame(columns=FLAG_COLUMNS), {"EURUSD": ANCHOR}))
    wf = paused.walk_forward(synthetic_panels, ANCHOR, ANCHOR + pd.Timedelta(days=4), calendar=synthetic_calendar)
    h1 = wf.forecasts.frame.query("symbol == 'EURUSD' and horizon == 'h1'")
    assert (h1["model"] == "ridge_pooled").all() and not h1["reason"].str.contains("paused").any()
    assert (wf.decisions["model"] == "ridge_pooled").all()
    at = ANCHOR + pd.Timedelta(days=2, hours=1, minutes=5)
    live = paused.forecast(synthetic_panels, at=at, calendar=synthetic_calendar).frame
    assert live.query("symbol == 'EURUSD' and horizon == 'h1'")["reason"].str.contains("paused").all()
    decision = paused.target(synthetic_panels, {}, at=at, calendar=synthetic_calendar).frame.set_index("symbol")
    assert decision.loc["EURUSD", "model"] == "har_seasonal" and "paused" in decision.loc["EURUSD", "reason"]


def test_the_monitor_replay_sizes_the_book_with_the_held_targets(synthetic_panels):
    """σ*² a hundred times the replay's own: the replayed book sits at the cap and q falls far under 1, so the replay
    used the held σ*², not one it measured itself."""
    config = VolConfig(symbols=("BTCUSDT",), book=BookConfig())
    state = VolEngine(config).fit(synthetic_panels, as_of=ANCHOR).state
    big = {s: BookTargets({c: 100 * v for c, v in t.variance.items()}, t.measured_at) for s, t in state.targets.items()}
    engine = VolEngine(config, dataclasses.replace(state, targets=big))
    at = pd.Timestamp("2025-04-20 12:00", tz="UTC")
    q = engine.monitor(synthetic_panels, at=at).flags.set_index("monitor").loc[str(Monitor.BOOK), "value"]
    plain = VolEngine(config).fit(synthetic_panels, as_of=ANCHOR).monitor(synthetic_panels, at=at)
    assert q < 0.5 < plain.flags.set_index("monitor").loc[str(Monitor.BOOK), "value"]


def test_target_raises_when_no_booked_symbol_can_decide(synthetic_panels):
    engine = VolEngine(books_config()).fit(synthetic_panels, as_of=ANCHOR)
    with pytest.raises(StaleStateError):
        engine.target(synthetic_panels, {}, at=ANCHOR + pd.Timedelta(days=90))
    one = engine.target({"BTCUSDT": synthetic_panels["BTCUSDT"]}, {}, at=pd.Timestamp("2025-04-15 14:05", tz="UTC"))
    assert list(one.frame["symbol"]) == ["BTCUSDT"] and isinstance(one.failed["EURUSD"], PanelError)
    unbooked = VolEngine(VolConfig(symbols=("BTCUSDT",), book=None)).fit(synthetic_panels, as_of=ANCHOR)
    with pytest.raises(VolError, match="no books"):
        unbooked.target(synthetic_panels, {}, at=pd.Timestamp("2025-04-15 14:05", tz="UTC"))


def _skipping(monkeypatch, symbol: str, skip: set) -> None:
    """``span_window`` finds no training window for ``symbol`` at the anchors in ``skip`` (its book is skipped there)."""
    real = engine_module.span_window
    monkeypatch.setattr(engine_module, "span_window", lambda gap, inst, anchor, months, *rest: (
        None if inst.name == symbol and anchor in skip else real(gap, inst, anchor, months, *rest)))


def test_targets_carry_over_one_skipped_refit_alike_live_and_in_walk_forward(synthetic_panels, monkeypatch):
    _skipping(monkeypatch, "BTCUSDT", {A1})
    config = VolConfig(symbols=("BTCUSDT",), book=BookConfig())
    wf = VolEngine(config).walk_forward(synthetic_panels, START, pd.Timestamp("2025-05-10", tz=NY))
    st = {s.anchor: s for s in wf.states}
    first = st[START.tz_convert("UTC")].targets["BTCUSDT"]
    assert "BTCUSDT" not in st[A1].targets and st[A2].targets["BTCUSDT"] == first
    live = VolEngine(config)
    for a in (START.tz_convert("UTC"), A1, A2):
        live = live.fit(synthetic_panels, as_of=a)
    assert live.state.targets["BTCUSDT"] == first


def test_targets_measured_again_after_two_skipped_refits_size_the_book_alike(synthetic_panels, monkeypatch):
    """Neither state before A3 holds σ*², so A3 measures it again, live and in walk-forward, and the walk-forward book
    sizes each window with its own state's σ*²."""
    _skipping(monkeypatch, "BTCUSDT", {A1, A2})
    config = VolConfig(symbols=("BTCUSDT",), book=BookConfig())
    wf = VolEngine(config).walk_forward(synthetic_panels, START, pd.Timestamp("2025-06-20", tz=NY))
    st = {s.anchor: s for s in wf.states}
    first, again = st[START.tz_convert("UTC")].targets["BTCUSDT"], st[A3].targets["BTCUSDT"]
    assert again != first and again.measured_at == A3
    d = wf.decisions.set_index("bar")
    assert (d.loc[d.index >= A3, "target_var"] == again.variance[Cadence.DAILY]).all()
    assert (d.loc[d.index < A1, "target_var"] == first.variance[Cadence.DAILY]).all()
    live = VolEngine(config)
    for a in (START.tz_convert("UTC"), A1, A2, A3):
        live = live.fit(synthetic_panels, as_of=a)
    bar = pd.Timestamp("2025-06-02 09:00", tz=NY).tz_convert("UTC")
    dec = live.target(synthetic_panels, {}, at=bar + H + pd.Timedelta(minutes=5)).frame.iloc[0]
    assert dec["trade"] and dec["target_w"] == pytest.approx(d.loc[bar, "target_w"], rel=1e-12)


def test_a_refit_at_a_held_anchor_keeps_the_targets(synthetic_panels):
    config = VolConfig(symbols=("BTCUSDT",), book=BookConfig())
    engine = VolEngine(config)
    for a in (START.tz_convert("UTC"), A1, A2):
        engine = engine.fit(synthetic_panels, as_of=a)
    first = engine.state.targets["BTCUSDT"]
    assert first.measured_at == START.tz_convert("UTC")
    again = engine.fit(synthetic_panels, as_of=A1)                                # replaces the previous state
    assert again.previous.anchor == A1 and again.previous.targets["BTCUSDT"] == first
    alone = VolEngine(config, engine.state).fit(synthetic_panels, as_of=A2)        # replaces the only held state
    assert alone.state.targets["BTCUSDT"] == first
