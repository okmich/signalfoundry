"""F2 and F3 on synthetic data (CI): live = walk-forward across refits and α reuse, α as a function of the anchor,
causality, the state round trip, the calendar rules, the F1 fallback and the refit errors, the default config."""
from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest

from okmich_quant_ml.volatility import (FXPIG_INSTRUMENTS, AssetClass, CalendarCoverageError, Fallback, ForecasterKind,
                                        HolidayDates, Horizon, Instrument, MarketCalendar, PanelError, PoolError,
                                        ReleaseCalendar, VolConfig, VolEngine, VolState, hourly_panel)
from okmich_quant_ml.volatility import engine as engine_module
from okmich_quant_ml.volatility.forecasters import fit_ridge

from .conftest import NY, synthetic_five_minute, synthetic_releases

START = pd.Timestamp("2025-03-03", tz=NY)
ANCHOR = pd.Timestamp("2025-03-31", tz=NY).tz_convert("UTC")          # grid index 1: α reused from 2025-03-03
H = pd.Timedelta(hours=1)
POOLED, OWN = ForecasterKind.RIDGE_POOLED, ForecasterKind.RIDGE_OWN
COMPARED = ["variance", "expected", "rv_star", "surprise", "next_bar", "model"]


def ridge_config(fallback: Fallback = Fallback.AUTO) -> VolConfig:
    """EURUSD on the pooled ridge and BTCUSDT on its own, at 1h and 4h; both symbols form the pool and the basket."""
    return VolConfig(symbols=("EURUSD", "BTCUSDT"), pool=("EURUSD", "BTCUSDT"), basket=("EURUSD", "BTCUSDT"),
                     forecaster={"EURUSD": {Horizon.H1: POOLED, Horizon.H4: POOLED},
                                 "BTCUSDT": {Horizon.H1: OWN, Horizon.H4: OWN}}, fallback=fallback)


def _wf(panels: dict, calendar: MarketCalendar, start: pd.Timestamp = START) -> pd.DataFrame:
    wf = VolEngine(ridge_config()).walk_forward(panels, start, calendar=calendar)
    return wf.forecasts.frame.set_index(["symbol", "bar", "horizon"]).sort_index()


@pytest.fixture(scope="module")
def ridge_wf(synthetic_panels, synthetic_calendar):
    return VolEngine(ridge_config()).walk_forward(synthetic_panels, START, calendar=synthetic_calendar)


def test_ridge_rows_come_from_the_configured_forecasters(ridge_wf):
    frame = ridge_wf.forecasts.frame
    models = frame.groupby(["symbol", "horizon"])["model"].unique().map(lambda m: tuple(sorted(m)))
    assert models[("EURUSD", "h1")] == ("ridge_pooled",) and models[("BTCUSDT", "h4")] == ("ridge_own",)
    assert models[("EURUSD", "day")] == ("har_seasonal",)
    assert (frame["reason"] == "").all()
    alphas = {st.anchor: st.pooled.alphas() for st in ridge_wf.states}
    assert alphas[ANCHOR] == alphas[START.tz_convert("UTC")]                          # reused within the cycle
    assert all(st.own["BTCUSDT"].smear.keys() == {"BTCUSDT"} for st in ridge_wf.states)
    assert all(set(st.pooled.smear) == {"EURUSD", "BTCUSDT"} for st in ridge_wf.states)


def test_ridge_live_equals_walk_forward(synthetic_panels, synthetic_calendar, ridge_wf, tmp_path):
    """A live loop that refits when due (a retune anchor, then an α reuse), saves and reloads, with bars still forming
    and the previous result as ``emitted``, equals walk-forward on every bar."""
    wf = ridge_wf.forecasts.frame.set_index(["symbol", "bar", "horizon"]).sort_index()
    config = ridge_config()
    engine, last = VolEngine(config), None
    times = [pd.Timestamp("2025-03-28 15:20", tz="UTC")] + [ANCHOR + k * pd.Timedelta(minutes=30) for k in range(4)]
    times += [pd.Timestamp("2025-04-15 08:30", tz="UTC"), pd.Timestamp("2025-05-27 13:00", tz="UTC")]
    for at in times:
        if (a := engine.due_anchor(at)) is not None:
            engine = engine.fit(synthetic_panels, as_of=a, calendar=synthetic_calendar)
            engine.save(tmp_path)
            engine = VolEngine.load(config, tmp_path)
        forming = {s: p[p.index < at] for s, p in synthetic_panels.items()}
        live = engine.forecast(forming, at=at, calendar=synthetic_calendar, emitted=last)
        frame = live.frame.set_index(["symbol", "bar", "horizon"]).sort_index()
        assert len(frame) == 2 * 3 and not live.failed
        pd.testing.assert_frame_equal(frame[COMPARED], wf.loc[frame.index, COMPARED], rtol=1e-12, atol=0)
        last = live


def test_alpha_is_a_function_of_the_anchor(synthetic_panels, synthetic_calendar, ridge_wf):
    """A run starting mid-cycle tunes again at the cycle's first anchor, so its α and forecasts equal a run from the
    cycle start."""
    later = pd.Timestamp("2025-04-28", tz=NY)
    mid = VolEngine(ridge_config()).walk_forward(synthetic_panels, later, calendar=synthetic_calendar)
    full = {st.anchor: st for st in ridge_wf.states}
    for st in mid.states:
        assert st.pooled.alphas() == full[st.anchor].pooled.alphas()
        assert st.own["BTCUSDT"].alphas() == full[st.anchor].own["BTCUSDT"].alphas()
        np.testing.assert_allclose(st.pooled.coef, full[st.anchor].pooled.coef, rtol=1e-12)
    a = mid.forecasts.frame.set_index(["symbol", "bar", "horizon"]).sort_index()
    b = ridge_wf.forecasts.frame.set_index(["symbol", "bar", "horizon"]).sort_index()
    pd.testing.assert_frame_equal(a[COMPARED], b.loc[a.index, COMPARED], rtol=1e-12, atol=0)


def test_ridge_prefix_invariance_and_future_perturbation(synthetic_panels, synthetic_calendar, ridge_wf):
    full = ridge_wf.forecasts.frame.set_index(["symbol", "bar", "horizon"]).sort_index()
    t = pd.Timestamp("2025-05-14 10:00", tz="UTC")
    cut = _wf({s: p[p.index <= t] for s, p in synthetic_panels.items()}, synthetic_calendar)
    common = cut.index.intersection(full.index)
    assert len(common) > 1000
    pd.testing.assert_frame_equal(cut.loc[common, COMPARED], full.loc[common, COMPARED], rtol=1e-12, atol=0)
    changed = {}
    for s, p in synthetic_panels.items():
        q = p.copy()
        later = q.index > t
        for col in ("rv", "rs_neg", "rs_pos", "bpv", "rq", "parkinson"):
            q.loc[later, col] = q.loc[later, col] * 7.0
        changed[s] = q
    moved = _wf(changed, synthetic_calendar)
    past = full.index[full.index.get_level_values("bar") <= t]
    pd.testing.assert_frame_equal(moved.loc[past, COMPARED], full.loc[past, COMPARED], rtol=1e-12, atol=0)


def test_ridge_state_round_trip(synthetic_panels, synthetic_calendar, tmp_path):
    config = ridge_config()
    engine = VolEngine(config).fit(synthetic_panels, as_of=START.tz_convert("UTC"), calendar=synthetic_calendar)
    engine = engine.fit(synthetic_panels, as_of=ANCHOR, calendar=synthetic_calendar)
    path = engine.save(tmp_path)
    assert not list(path.glob("*.pkl"))
    loaded = VolState.load(path)
    st = engine.state
    assert loaded.coverage_end == st.coverage_end and loaded.refit_index == st.refit_index == 1
    assert list(loaded.basket_profiles) == list(st.basket_profiles)
    for a, b in ((st.pooled, loaded.pooled), (st.own["BTCUSDT"], loaded.own["BTCUSDT"])):
        assert a.columns == b.columns and a.alphas() == b.alphas()
        np.testing.assert_array_equal(a.coef, b.coef)
        assert all(np.array_equal(a.smear[s], b.smear[s]) for s in a.smear)
    at = pd.Timestamp("2025-04-15 08:30", tz="UTC")
    before = engine.forecast(synthetic_panels, at=at, calendar=synthetic_calendar).frame
    after = VolEngine.load(config, tmp_path).forecast(synthetic_panels, at=at, calendar=synthetic_calendar).frame
    pd.testing.assert_frame_equal(before, after)


@pytest.fixture(scope="module")
def fitted(synthetic_panels, synthetic_calendar):
    return VolEngine(ridge_config()).fit(synthetic_panels, as_of=ANCHOR, calendar=synthetic_calendar)


def _ridge_rows(frame: pd.DataFrame) -> pd.DataFrame:
    return frame[frame["horizon"].isin(["h1", "h4"])]


def test_short_calendar_falls_back_to_f1_or_raises(synthetic_panels, synthetic_calendar, fitted):
    at = pd.Timestamp("2025-04-15 08:30", tz="UTC")
    events = synthetic_releases("2023-01", "2025-03")                    # coverage ends 2025-04-01
    short = MarketCalendar(holidays=synthetic_calendar.holidays,
                           releases=ReleaseCalendar(events, frozenset(pd.period_range("2023-01", "2025-03", freq="M"))))
    frame = fitted.forecast(synthetic_panels, at=at, calendar=short).frame
    rows = _ridge_rows(frame)
    assert (rows["model"] == "har_seasonal").all() and rows["reason"].str.contains("covers until").all()
    f1 = VolEngine(VolConfig(symbols=("EURUSD", "BTCUSDT"))).fit(synthetic_panels, as_of=ANCHOR)
    plain = f1.forecast(synthetic_panels, at=at).frame
    np.testing.assert_allclose(rows["variance"].to_numpy(), _ridge_rows(plain)["variance"].to_numpy(), rtol=1e-12)
    strict = VolEngine(ridge_config(Fallback.RAISE), fitted.state)
    with pytest.raises(CalendarCoverageError):
        strict.forecast(synthetic_panels, at=at, calendar=short)


def test_an_unfetched_month_falls_back(synthetic_panels, synthetic_calendar, fitted):
    at = pd.Timestamp("2025-04-15 08:30", tz="UTC")
    months = frozenset(m for m in pd.period_range("2023-01", "2026-12", freq="M") if str(m) != "2025-04")
    hole = MarketCalendar(holidays=synthetic_calendar.holidays,
                          releases=ReleaseCalendar(synthetic_calendar.releases.events, months))
    rows = _ridge_rows(fitted.forecast(synthetic_panels, at=at, calendar=hole).frame)
    assert (rows["model"] == "har_seasonal").all() and rows["reason"].str.contains("not fetched for").all()


def test_a_missing_basket_panel_falls_back(synthetic_panels, synthetic_calendar, fitted):
    at = pd.Timestamp("2025-04-15 08:30", tz="UTC")
    result = fitted.forecast({"EURUSD": synthetic_panels["EURUSD"]}, at=at, calendar=synthetic_calendar)
    rows = _ridge_rows(result.frame)
    assert set(result.failed) == {"BTCUSDT"} and set(rows["symbol"]) == {"EURUSD"}
    assert (rows["model"] == "har_seasonal").all() and rows["reason"].str.contains("basket panels").all()
    strict = VolEngine(ridge_config(Fallback.RAISE), fitted.state)
    with pytest.raises(PoolError):
        strict.forecast({"EURUSD": synthetic_panels["EURUSD"]}, at=at, calendar=synthetic_calendar)


def test_a_symbol_without_a_ridge_fit_falls_back(synthetic_panels, synthetic_calendar):
    btc = synthetic_panels["BTCUSDT"]                     # exactly 4 weeks: enough for F1, not for a ridge window
    panels = {"EURUSD": synthetic_panels["EURUSD"], "BTCUSDT": btc[btc.index >= ANCHOR - pd.Timedelta(days=28)]}
    engine = VolEngine(ridge_config()).fit(panels, as_of=ANCHOR, calendar=synthetic_calendar)
    assert "BTCUSDT" not in engine.state.own and "BTCUSDT" in engine.state.ridge_skipped
    # BTCUSDT was EURUSD's only other basket symbol: the cross-asset input is missing on every row, no fit row is
    # complete, so the pooled fit is skipped too (the study drops incomplete fit rows)
    assert engine.state.pooled is None and "finite ridge fit rows" in engine.state.ridge_skipped["pooled"]
    rows = _ridge_rows(engine.forecast(panels, at=pd.Timestamp("2025-04-15 08:30", tz="UTC"),
                                       calendar=synthetic_calendar).frame)
    assert (rows["model"] == "har_seasonal").all()
    assert rows.loc[rows["symbol"] == "BTCUSDT", "reason"].str.contains("no F3 fit").all()
    assert rows.loc[rows["symbol"] == "EURUSD", "reason"].str.contains("no F2 fit").all()


def test_a_refit_needs_the_calendar_and_the_basket(synthetic_panels, synthetic_calendar):
    with pytest.raises(CalendarCoverageError):
        VolEngine(ridge_config()).fit(synthetic_panels, as_of=ANCHOR)
    with pytest.raises(PoolError):
        VolEngine(ridge_config()).fit({"EURUSD": synthetic_panels["EURUSD"]}, as_of=ANCHOR,
                                      calendar=synthetic_calendar)


def test_release_calendar_rules():
    ff = synthetic_releases("2025-01", "2025-12")
    shutdown, unfetched = pd.Period("2025-10", freq="M"), pd.Period("2025-06", freq="M")
    month = np.asarray(pd.DatetimeIndex(ff["timestamp_utc"]).tz_convert(NY).tz_localize(None).to_period("M"))
    central_banks = ff["event_name"].isin(["EU_ECB_RATE_DECISION", "UK_BOE_RATE_DECISION"]).to_numpy()
    ff = ff[((month != shutdown) | central_banks) & (month != unfetched)]   # the shutdown kept only central banks
    agency = synthetic_releases("2025-01", "2026-06").query("event_name == 'US_CPI'")
    cal = ReleaseCalendar.from_files(ff, agency)
    assert shutdown in cal.fetched_months and unfetched not in cal.fetched_months
    cal.check(pd.Timestamp("2025-10-02", tz="UTC"), pd.Timestamp("2025-10-31", tz="UTC"))     # the shutdown passes
    with pytest.raises(CalendarCoverageError, match="not fetched"):
        cal.check(pd.Timestamp("2025-05-20", tz="UTC"), pd.Timestamp("2025-06-02", tz="UTC"))
    assert cal.coverage_end == pd.Timestamp("2026-01-01", tz=NY).tz_convert("UTC")    # last month with all five
    with pytest.raises(CalendarCoverageError, match="covers until"):
        cal.check(pd.Timestamp("2025-12-20", tz="UTC"), pd.Timestamp("2026-01-02", tz="UTC"))
    hol = HolidayDates.standard(2024, 2026)
    flags = hol.flags(np.array(["2025-12-25", "2025-08-25", "2025-05-06", "NaT"], dtype="datetime64[ns]"))
    np.testing.assert_array_equal(flags[:3], [[1, 1, 0], [0, 1, 0], [0, 0, 1]])           # Christmas, UK bank, Japan
    assert np.isnan(flags[3]).all()
    with pytest.raises(CalendarCoverageError):
        hol.flags(np.array(["2027-01-04"], dtype="datetime64[ns]"))


def test_the_default_config():
    config = VolConfig.default(["EURUSD", "BTCUSDT", "US500"])
    assert config.forecaster["EURUSD"][Horizon.H1] is POOLED and config.forecaster["US500"][Horizon.H4] is POOLED
    assert config.forecaster["BTCUSDT"][Horizon.H1] is OWN
    assert all(config.forecaster[s][Horizon.DAY] is ForecasterKind.HAR_SEASONAL for s in config.symbols)
    outside = VolConfig.default(["EURUSD"], pool=("GBPUSD",))
    assert outside.forecaster["EURUSD"][Horizon.H1] is OWN
    assert config.digest() != VolConfig(symbols=config.symbols).digest()
    assert not VolConfig.default(["EURUSD"], horizons=(Horizon.DAY,)).uses_ridge
    with pytest.raises(ValueError, match="not among the horizons"):
        VolConfig(symbols=("EURUSD",), horizons=(Horizon.H1,), forecaster={"EURUSD": {Horizon.H4: OWN}})
    with pytest.raises(ValueError, match="no Instrument"):
        VolConfig.default(["NOPE"])
    with pytest.raises(ValueError, match="chooses the forecasters"):
        VolConfig.default(["EURUSD"], forecaster={})


# -- a third basket symbol, so one symbol's gap leaves the others a cross-asset input ------------------------------
TRIO = ("EURUSD", "BTCUSDT", "GBPUSD")
FIRST = START.tz_convert("UTC")


def trio_config(fallback: Fallback = Fallback.AUTO) -> VolConfig:
    return VolConfig(symbols=("EURUSD", "BTCUSDT"), pool=TRIO, basket=TRIO, fallback=fallback,
                     forecaster={"EURUSD": {Horizon.H1: POOLED, Horizon.H4: POOLED},
                                 "BTCUSDT": {Horizon.H1: OWN, Horizon.H4: OWN}})


@pytest.fixture(scope="module")
def trio(synthetic_panels):
    """The three symbols, BTCUSDT from 2024-12-30: F1 at the grid anchor 2025-03-03 but one week of bars before that
    anchor's ridge cutoff (2025-01-07; a pool member needs 4), so no F3 there; an F3 from the next anchor on (cutoff
    2025-02-04, five weeks)."""
    gbp = hourly_panel(synthetic_five_minute("2024-01-01", "2025-07-01", seed=5), FXPIG_INSTRUMENTS["GBPUSD"])
    btc = synthetic_panels["BTCUSDT"]
    return {"EURUSD": synthetic_panels["EURUSD"], "GBPUSD": gbp,
            "BTCUSDT": btc[btc.index >= pd.Timestamp("2024-12-30", tz="UTC")]}


def test_raise_fails_only_that_symbol_in_walk_forward(trio, synthetic_calendar):
    wf = VolEngine(trio_config(Fallback.RAISE)).walk_forward(trio, START, START + pd.Timedelta(days=20),
                                                             calendar=synthetic_calendar)
    assert set(wf.forecasts.frame["symbol"]) == {"EURUSD"}
    assert isinstance(wf.forecasts.failed["BTCUSDT"], PanelError) and "no F3 fit" in str(wf.forecasts.failed["BTCUSDT"])


def test_alpha_of_a_symbol_first_fitted_mid_cycle_is_the_same_cold(trio, synthetic_calendar, monkeypatch):
    """BTCUSDT's F3 is first fitted (and tuned) at grid anchor 1. Walk-forward reuses that α at anchor 2; a cold fit at
    anchor 2 refits anchors 0 and 1 to find it, so it reuses it too instead of tuning at anchor 2."""
    third = pd.Timestamp("2025-04-28", tz=NY).tz_convert("UTC")
    wf = VolEngine(trio_config()).walk_forward(trio, START, third + pd.Timedelta(days=3), calendar=synthetic_calendar)
    states = {st.anchor: st for st in wf.states}
    assert "BTCUSDT" not in states[FIRST].own and "BTCUSDT" in states[ANCHOR].own
    own_calls = []
    real = engine_module.fit_ridge

    def spy(x, y, fit_rows, cal_rows, columns, alphas=None, min_rows=1):
        if len(columns) == 42:
            own_calls.append(alphas is None)
        return real(x, y, fit_rows, cal_rows, columns, alphas, min_rows)

    monkeypatch.setattr(engine_module, "fit_ridge", spy)
    cold = VolEngine(trio_config()).fit(trio, as_of=third, calendar=synthetic_calendar).state
    assert own_calls == [True, False]                     # tuned at anchor 1 while searching, reused at anchor 2
    assert cold.own["BTCUSDT"].alphas() == states[third].own["BTCUSDT"].alphas()
    np.testing.assert_allclose(cold.own["BTCUSDT"].coef, states[third].own["BTCUSDT"].coef, rtol=1e-12)
    np.testing.assert_allclose(cold.pooled.coef, states[third].pooled.coef, rtol=1e-12)


def test_a_seed_refit_the_calendar_cannot_cover_does_not_stop_the_run(synthetic_panels, synthetic_calendar):
    """The release file starts 12 months before the first anchor: every window refits, the seed refit 28 days earlier
    cannot. AUTO records it and runs; RAISE stops."""
    months = frozenset(pd.period_range("2024-03", "2026-12", freq="M"))
    late = MarketCalendar(holidays=synthetic_calendar.holidays,
                          releases=ReleaseCalendar(synthetic_calendar.releases.events, months))
    wf = VolEngine(ridge_config()).walk_forward(synthetic_panels, START, START + pd.Timedelta(days=10), calendar=late)
    frame = wf.forecasts.frame
    assert not wf.forecasts.failed and (frame.loc[frame["horizon"] != "day", "model"] != "har_seasonal").all()
    with pytest.raises(CalendarCoverageError):
        VolEngine(ridge_config(Fallback.RAISE)).walk_forward(synthetic_panels, START, START + pd.Timedelta(days=10),
                                                             calendar=late)


def test_a_missing_f3_leaves_the_f2_horizons_on_f2(synthetic_panels, synthetic_calendar):
    config = VolConfig(symbols=("EURUSD", "BTCUSDT"), pool=("EURUSD", "BTCUSDT"), basket=("EURUSD", "BTCUSDT"),
                       forecaster={"EURUSD": {Horizon.H1: POOLED, Horizon.H4: OWN}})
    state = VolEngine(config).fit(synthetic_panels, as_of=ANCHOR, calendar=synthetic_calendar).state
    gap = dataclasses.replace(state, own={}, ridge_skipped={"EURUSD": "a test gap"})
    frame = VolEngine(config, gap).forecast(synthetic_panels, at=pd.Timestamp("2025-04-15 08:30", tz="UTC"),
                                            calendar=synthetic_calendar).frame.set_index(["symbol", "horizon"])
    assert frame.loc[("EURUSD", "h1"), "model"] == "ridge_pooled" and frame.loc[("EURUSD", "h1"), "reason"] == ""
    assert frame.loc[("EURUSD", "h4"), "model"] == "har_seasonal"
    assert "a test gap" in frame.loc[("EURUSD", "h4"), "reason"]


def test_a_symbol_key_other_than_the_instrument_name(synthetic_panels, synthetic_calendar):
    instruments = {"EURUSD.r": Instrument("EURUSD", AssetClass.FX, 1e-5), "BTCUSDT": FXPIG_INSTRUMENTS["BTCUSDT"]}
    names = ("EURUSD.r", "BTCUSDT")
    config = VolConfig(symbols=names, instruments=instruments, pool=names, basket=names,
                       forecaster={"EURUSD.r": {Horizon.H1: OWN}, "BTCUSDT": {Horizon.H1: POOLED}})
    panels = {"EURUSD.r": synthetic_panels["EURUSD"], "BTCUSDT": synthetic_panels["BTCUSDT"]}
    engine = VolEngine(config).fit(panels, as_of=ANCHOR, calendar=synthetic_calendar)
    frame = engine.forecast(panels, at=pd.Timestamp("2025-04-15 08:30", tz="UTC"), calendar=synthetic_calendar).frame
    h1 = frame[frame["horizon"] == "h1"].set_index("symbol")["model"]
    assert h1["EURUSD.r"] == "ridge_own" and h1["BTCUSDT"] == "ridge_pooled"


def test_alpha_tuning_needs_finite_calibration_targets():
    rng = np.random.default_rng(0)
    x, y = rng.standard_normal((300, 4)), rng.standard_normal((300, 3))
    fit_rows, cal_rows = np.arange(0, 240), np.arange(250, 300)
    fit_ridge(x, y, fit_rows, cal_rows, ("a", "b", "c", "d"))
    y[cal_rows, 2] = np.nan
    with pytest.raises(PanelError, match="no finite calibration row"):
        fit_ridge(x, y, fit_rows, cal_rows, ("a", "b", "c", "d"))


# -- the user's review of step 3 --------------------------------------------------------------------------------------
def test_coverage_is_decided_per_origin_so_a_longer_run_changes_nothing_earlier(synthetic_panels, synthetic_calendar):
    """The release calendar ends 2025-05-01: origins whose next trading day it covers stay on ridge, later ones fall
    back one by one, and a run ending earlier gives the same earlier rows."""
    events = synthetic_releases("2023-01", "2025-04")
    fetched = frozenset(pd.period_range("2023-01", "2025-04", freq="M"))
    short_cal = MarketCalendar(holidays=synthetic_calendar.holidays, releases=ReleaseCalendar(events, fetched))
    engine = VolEngine(ridge_config())
    long = engine.walk_forward(synthetic_panels, START, pd.Timestamp("2025-05-20", tz="UTC"), calendar=short_cal)
    short = engine.walk_forward(synthetic_panels, START, pd.Timestamp("2025-04-25", tz="UTC"), calendar=short_cal)
    a = long.forecasts.frame.set_index(["symbol", "bar", "horizon"]).sort_index()
    b = short.forecasts.frame.set_index(["symbol", "bar", "horizon"]).sort_index()
    pd.testing.assert_frame_equal(a.loc[b.index, COMPARED + ["reason"]], b[COMPARED + ["reason"]], rtol=1e-12, atol=0)
    h1 = a.xs("h1", level="horizon").loc["EURUSD"]
    end = short_cal.releases.coverage_end
    assert (h1.loc[h1.index < end - pd.Timedelta(days=2), "model"] == "ridge_pooled").all()
    late = h1[h1.index >= end]
    assert len(late) and (late["model"] == "har_seasonal").all() and late["reason"].str.contains("covers until").all()


def test_emitted_never_changes_the_model_of_the_current_forecast(synthetic_panels, synthetic_calendar, fitted):
    """April 2025 was not fetched: the last April bar falls back, the first May bar does not, with or without the
    previous result as ``emitted``."""
    months = frozenset(m for m in pd.period_range("2023-01", "2026-12", freq="M") if str(m) != "2025-04")
    hole = MarketCalendar(holidays=synthetic_calendar.holidays,
                          releases=ReleaseCalendar(synthetic_calendar.releases.events, months))
    first_may = pd.Timestamp("2025-05-01", tz=NY).tz_convert("UTC")              # 04:00 UTC
    issued = fitted.forecast(synthetic_panels, at=first_may, calendar=hole)       # the last April bar
    plain = fitted.forecast(synthetic_panels, at=first_may + H, calendar=hole).frame
    logged = fitted.forecast(synthetic_panels, at=first_may + H, calendar=hole, emitted=issued).frame
    for frame in (plain, logged):
        rows = frame[(frame["symbol"] == "EURUSD") & (frame["horizon"] == "h1")]
        assert rows["bar"].iloc[0] == first_may and rows["model"].iloc[0] == "ridge_pooled"
    assert issued.frame.query("symbol == 'EURUSD' and horizon == 'h1'")["model"].iloc[0] == "har_seasonal"
    np.testing.assert_allclose(plain.query("horizon == 'h1'")["variance"].to_numpy(),
                               logged.query("horizon == 'h1'")["variance"].to_numpy(), rtol=1e-12)


def test_a_forming_basket_bar_never_reaches_a_refit(trio, synthetic_calendar):
    """GBPUSD is in the basket but not configured, so its profile is fitted for the cross-asset input alone: a bar
    still forming at ``as_of`` must not enter it."""
    as_of = pd.Timestamp("2025-04-28 14:30", tz="UTC")
    forming = as_of.floor("h")                                                     # closes at 15:00
    gbp = trio["GBPUSD"].copy()
    gbp.loc[forming, "rv"] *= 50.0
    a = VolEngine(trio_config()).fit(trio, as_of=as_of, calendar=synthetic_calendar).state
    b = VolEngine(trio_config()).fit({**trio, "GBPUSD": gbp}, as_of=as_of, calendar=synthetic_calendar).state
    np.testing.assert_array_equal(a.basket_profiles["GBPUSD"].slot_mean, b.basket_profiles["GBPUSD"].slot_mean)
    np.testing.assert_array_equal(a.pooled.coef, b.pooled.coef)
    np.testing.assert_array_equal(a.own["BTCUSDT"].coef, b.own["BTCUSDT"].coef)


def test_an_empty_basket_panel_is_a_missing_one(synthetic_panels, synthetic_calendar, fitted):
    panels = {"EURUSD": synthetic_panels["EURUSD"], "BTCUSDT": synthetic_panels["BTCUSDT"].iloc[:0]}
    result = fitted.forecast(panels, at=pd.Timestamp("2025-04-15 08:30", tz="UTC"), calendar=synthetic_calendar)
    rows = _ridge_rows(result.frame)
    assert "empty" in str(result.failed["BTCUSDT"])
    assert (rows["model"] == "har_seasonal").all() and rows["reason"].str.contains("basket panels").all()
