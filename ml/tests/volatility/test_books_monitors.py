"""The books (V1-V3) and the monitors on synthetic data (CI): the daily book's rule, live ``target`` = walk-forward
(gate 3 for the books), the decision rules, validation, the fixed annual target, the state round trip, the monitors with
a ridge pause and its clear, and the forecast log."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from okmich_quant_ml.volatility import (Action, BookConfig, BookKind, Cadence, ForecastLog, Monitor, SpanForecaster,
                                        TargetMode, VolConfig, VolEngine, VolState)
from okmich_quant_ml.volatility import engine as engine_module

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
    held_before = np.r_[np.nan, d["held_w"].to_numpy()[:-1]]
    moved = d["trade"].to_numpy()[1:]
    gap = np.abs(np.log(d["target_w"].to_numpy()[1:] / held_before[1:]))
    assert (gap[moved] > 0.20).all() and (gap[~moved] <= 0.20).all() and 0 < moved.mean() < 0.5


def test_live_target_equals_walk_forward(synthetic_panels, books_wf, tmp_path):
    """Refit when due, save and reload, decide every hour with the weights held so far (from walk-forward's at the
    start) and bars still forming: the decisions equal walk-forward's (gate 3 for the books)."""
    config = books_config()
    ref = books_wf.decisions.set_index(["symbol", "bar"])
    hours = pd.date_range(ANCHOR - pd.Timedelta(days=2), ANCHOR + pd.Timedelta(days=3), freq="h")
    hours += pd.Timedelta(minutes=5)
    before = books_wf.decisions[books_wf.decisions["bar"] < hours[0] - H]
    held = before.groupby("symbol")["held_w"].last().to_dict()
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
                held[row.symbol] = row.target_w
            if (row.symbol, row.bar) in ref.index:
                want = ref.loc[(row.symbol, row.bar)]
                assert row.target_w == pytest.approx(want["held_w"], rel=1e-12)
                assert row.forecast == pytest.approx(want["forecast"], rel=1e-12)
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
    assert not dec.loc["BTCUSDT", "trade"] and dec.loc["BTCUSDT", "target_w"] == 0.7
    assert "not a decision bar" in dec.loc["BTCUSDT", "reason"]
    nine = pd.Timestamp("2025-04-15 14:05", tz="UTC")                               # the 09:00 New York bar closed
    dec = engine.target(synthetic_panels, {"BTCUSDT": 0.7}, at=nine).frame.set_index("symbol")
    assert dec.loc["BTCUSDT", "trade"] and dec.loc["BTCUSDT", "target_w"] != 0.7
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


def test_monitors_pause_the_ridge_and_clear_after_a_later_refit(synthetic_panels, synthetic_calendar, tmp_path,
                                                                monkeypatch):
    config = ridge_config()
    engine = VolEngine(config).fit(synthetic_panels, as_of=ANCHOR, calendar=synthetic_calendar)
    at = pd.Timestamp("2025-04-20 12:00", tz="UTC")
    monkeypatch.setattr(engine_module, "RIDGE_QLIKE_RATIO", dict.fromkeys(engine_module.RIDGE_QLIKE_RATIO, 10.0))
    report = engine.monitor(synthetic_panels, at=at, calendar=synthetic_calendar)
    flags = report.flags.set_index(["symbol", "monitor"])
    assert flags.loc[("EURUSD", str(Monitor.FRESHNESS)), "action"] == str(Action.OK)
    assert np.isfinite(flags.loc[("EURUSD", str(Monitor.RIDGE)), "value"])
    assert np.isfinite(flags.loc[("BTCUSDT", str(Monitor.BOOK)), "value"])
    assert not report.paused
    monkeypatch.setattr(engine_module, "RIDGE_QLIKE_RATIO", dict.fromkeys(engine_module.RIDGE_QLIKE_RATIO, 0.0))
    tripped = engine.monitor(synthetic_panels, at=at, calendar=synthetic_calendar)
    assert set(tripped.paused) == {"EURUSD", "BTCUSDT"}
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
    monkeypatch.setattr(engine_module, "RIDGE_QLIKE_RATIO", dict.fromkeys(engine_module.RIDGE_QLIKE_RATIO, 10.0))
    same = paused.monitor(synthetic_panels, at=at, calendar=synthetic_calendar)
    assert set(same.paused) == {"EURUSD", "BTCUSDT"}                                 # no later refit yet
    later = paused.fit(synthetic_panels, as_of=pd.Timestamp("2025-04-28", tz=NY).tz_convert("UTC"),
                       calendar=synthetic_calendar)
    unscored = later.forecast(synthetic_panels, at=pd.Timestamp("2025-05-09 12:05", tz="UTC"),
                              calendar=synthetic_calendar).frame.assign(next_bar=pd.NaT)
    log = ForecastLog(tmp_path / "unscored")
    log.append_forecasts(unscored)                                                   # no realised value yet
    waiting = later.monitor(synthetic_panels, at=pd.Timestamp("2025-05-10 12:00", tz="UTC"),
                            calendar=synthetic_calendar, log=log)
    assert set(waiting.paused) == {"EURUSD", "BTCUSDT"}                              # never cleared without evidence
    cleared = later.monitor(synthetic_panels, at=pd.Timestamp("2025-05-10 12:00", tz="UTC"),
                            calendar=synthetic_calendar)
    assert not cleared.paused
    ridge_flags = cleared.flags.query("monitor == 'ridge_still_earning'")
    assert (ridge_flags["action"] == str(Action.CLEARED)).all() and np.isfinite(ridge_flags["value"]).all()


def test_the_forecast_log_and_the_monitors_reading_it(synthetic_panels, synthetic_calendar, tmp_path):
    config = ridge_config()
    engine = VolEngine(config).fit(synthetic_panels, as_of=ANCHOR, calendar=synthetic_calendar)
    log = ForecastLog(tmp_path / "log")
    times = pd.date_range("2025-04-01 00:05", "2025-04-20 00:05", freq="6h", tz="UTC")
    issued = []
    for at in times:
        issued.append(engine.forecast(synthetic_panels, at=at, calendar=synthetic_calendar).frame)
        log.append_forecasts(issued[-1])
        log.append_decisions(engine.target(synthetic_panels, {}, at=at, calendar=synthetic_calendar).frame)
    log.append_forecasts(issued[-1])                                                  # the same rows again
    read = log.forecasts(times[0] - pd.Timedelta(days=1), times[-1])
    keys = ["symbol", "bar", "horizon"]
    want = pd.concat(issued).drop_duplicates(keys, keep="last")                       # weekends repeat EURUSD's bar
    assert not read.duplicated(keys).any() and len(read) == len(want)
    assert {m.name for m in (tmp_path / "log").iterdir()} == {"forecasts_2025-03.parquet", "forecasts_2025-04.parquet",
                                                              "decisions_2025-03.parquet", "decisions_2025-04.parquet"}
    report = engine.monitor(synthetic_panels, at=times[-1] + pd.Timedelta(hours=2), calendar=synthetic_calendar,
                            log=log)
    assert np.isfinite(report.flags.query("monitor == 'ridge_still_earning'")["value"]).all()
