"""Live and accounting contracts: the missed-decision catch-up and no second trade on an executed decision, issuance
times, the book accounting across a reopen and across a missing bar inside an hour, the scheduled decision count,
closed outcomes only, weekly decision bars from the whole week, bad values (rv, the clock fields) scoped to what reads
them, the one ridge cutoff with fit-side preprocessing, the basket read by rows, an unusable smear falling back,
malformed inputs, sparse finer bars and a declared bar size, unknown costs, the α recovery rule and a schema
upgrade's state folder."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from okmich_quant_ml.volatility import (FXPIG_INSTRUMENTS, BookConfig, BookKind, Cadence, HolidayDates, MarketCalendar,
                                        PanelError, ReleaseCalendar, SpanForecaster, StateMismatchError,
                                        StateVersionError, TargetMode, VolConfig, VolEngine, hourly_panel,
                                        hourly_panels, saved_states)
from okmich_quant_ml.volatility.books import held_book, simulate, span_sum, span_window, weekly, with_gap
from okmich_quant_ml.volatility.forecasters import fit_ridge_prep, ridge_cutoff
from okmich_quant_ml.volatility.inputs import ridge_rows
from okmich_quant_ml.volatility.panel import five_minute_bars

from .conftest import NY, synthetic_releases
from .test_ridge import ridge_config

START = pd.Timestamp("2025-03-03", tz=NY)
ANCHOR = pd.Timestamp("2025-03-31", tz=NY).tz_convert("UTC")
A2 = pd.Timestamp("2025-04-28", tz=NY).tz_convert("UTC")
H = pd.Timedelta(hours=1)
FIVE = pd.Timedelta(minutes=5)


def books_config(cadence: Cadence = Cadence.DAILY) -> VolConfig:
    return VolConfig(symbols=("EURUSD", "BTCUSDT"), book={"EURUSD": BookConfig(kind=BookKind.BAND,
                                                                               allow_any_class=True),
                                                          "BTCUSDT": BookConfig(cadence=cadence)})


@pytest.fixture(scope="module")
def daily_wf(synthetic_panels):
    return VolEngine(books_config()).walk_forward(synthetic_panels, START, pd.Timestamp("2025-05-10", tz=NY))


def _engine(config: VolConfig, panels: dict, *anchors: pd.Timestamp) -> VolEngine:
    engine = VolEngine(config)
    for a in anchors:
        engine = engine.fit(panels, as_of=a)
    return engine


# -- a missed V1 decision is caught up at the next call, with that bar's own forecast -------------------------------
def test_a_missed_daily_decision_is_caught_up_with_its_own_forecast(synthetic_panels, daily_wf):
    engine = _engine(books_config(), synthetic_panels, START.tz_convert("UTC"), ANCHOR)
    nine = pd.Timestamp("2025-04-15 09:00", tz=NY).tz_convert("UTC")                  # the 10:00 call never ran
    later = nine + pd.Timedelta(hours=3, minutes=5)
    want = daily_wf.decisions.set_index(["symbol", "bar"]).loc[("BTCUSDT", nine)]
    prior = nine - pd.Timedelta(days=1)
    caught = engine.target(synthetic_panels, {"BTCUSDT": 0.5}, at=later,
                           last_decision={"BTCUSDT": prior}).frame.set_index("symbol").loc["BTCUSDT"]
    assert caught["trade"] and caught["decision_bar"] == nine and "catch-up" in caught["reason"]
    assert caught["target_w"] == pytest.approx(want["target_w"], rel=1e-12) and caught["next_w"] == caught["target_w"]
    assert caught["bar"] == later.floor("h") - H and caught["held_w"] == 0.5
    done = engine.target(synthetic_panels, {"BTCUSDT": 0.5}, at=later, last_decision={"BTCUSDT": nine}).frame
    assert not done.set_index("symbol").loc["BTCUSDT", "trade"]                       # already acted on
    off = engine.target(synthetic_panels, {"BTCUSDT": 0.5}, at=later).frame.set_index("symbol").loc["BTCUSDT"]
    assert not off["trade"] and "not a decision bar" in off["reason"]                 # no dict: no catch-up
    fresh = engine.target(synthetic_panels, {}, at=later, last_decision={}).frame.set_index("symbol")
    assert fresh.loc["BTCUSDT", "trade"] and fresh.loc["BTCUSDT", "decision_bar"] == nine


def test_a_missed_weekly_decision_is_caught_up(synthetic_panels):
    config = books_config(Cadence.WEEKLY)
    wf = VolEngine(config).walk_forward(synthetic_panels, START, pd.Timestamp("2025-04-20", tz=NY))
    engine = _engine(config, synthetic_panels, START.tz_convert("UTC"), ANCHOR)
    monday = pd.Timestamp("2025-04-07 09:00", tz=NY).tz_convert("UTC")
    wednesday = pd.Timestamp("2025-04-09 11:05", tz=NY).tz_convert("UTC")
    row = engine.target(synthetic_panels, {"BTCUSDT": 0.4}, at=wednesday,
                        last_decision={"BTCUSDT": monday - pd.Timedelta(weeks=1)}).frame.set_index("symbol")
    want = wf.decisions.set_index(["symbol", "bar"]).loc[("BTCUSDT", monday)]
    assert row.loc["BTCUSDT", "trade"] and row.loc["BTCUSDT", "decision_bar"] == monday
    assert row.loc["BTCUSDT", "target_w"] == pytest.approx(want["target_w"], rel=1e-12)


def test_a_decision_already_executed_is_not_traded_again_in_its_hour(synthetic_panels):
    """A second call a minute after the first, with the executed decision bar acknowledged: no trade, the weight held
    stays; without ``last_decision`` every call in the decision hour trades (the instruction is a weight)."""
    engine = _engine(books_config(), synthetic_panels, START.tz_convert("UTC"), ANCHOR)
    nine = pd.Timestamp("2025-04-15 09:00", tz=NY).tz_convert("UTC")
    first = nine + H + pd.Timedelta(seconds=30)
    row = engine.target(synthetic_panels, {"BTCUSDT": 0.5}, at=first,
                        last_decision={"BTCUSDT": nine - pd.Timedelta(days=1)}).frame.set_index("symbol").loc["BTCUSDT"]
    assert row["trade"] and row["decision_bar"] == nine
    again = first + pd.Timedelta(minutes=1)
    repeat = engine.target(synthetic_panels, {"BTCUSDT": row["next_w"]}, at=again,
                           last_decision={"BTCUSDT": nine}).frame.set_index("symbol").loc["BTCUSDT"]
    assert not repeat["trade"] and repeat["next_w"] == row["next_w"] and "already executed" in repeat["reason"]
    assert repeat["target_w"] == row["target_w"] and repeat["decision_bar"] == nine
    plain = engine.target(synthetic_panels, {"BTCUSDT": 0.5}, at=again).frame.set_index("symbol").loc["BTCUSDT"]
    assert plain["trade"]


# -- issuance time next to the information time ---------------------------------------------------------------------
def test_live_rows_carry_their_issuance_time(synthetic_panels, daily_wf):
    engine = _engine(books_config(), synthetic_panels, ANCHOR)
    at = pd.Timestamp("2025-04-15 17:05", tz="UTC")                                # two bars late: 14:00 is the latest
    late = {s: p[p.index <= pd.Timestamp("2025-04-15 14:00", tz="UTC")] for s, p in synthetic_panels.items()}
    f = engine.forecast(late, at=at).frame
    assert (f["issued_at"] == at).all() and (f["available_at"] == f["bar"] + H).all()
    assert (engine.target(late, {}, at=at).frame["issued_at"] == at).all()
    wf = daily_wf.forecasts.frame
    assert (wf["issued_at"] == wf["available_at"]).all()
    assert (daily_wf.decisions["issued_at"] == daily_wf.decisions["bar"] + H).all()


# -- the book's exposure splits at the fill, the gap counted once ---------------------------------------------------
def _fx_five_minute(jump: float) -> pd.DataFrame:
    """Two FX trading days of flat 5-minute bars, the roll hour empty; the reopen opens at ``jump`` x the close."""
    idx = pd.date_range(pd.Timestamp("2025-04-15 09:00", tz=NY), pd.Timestamp("2025-04-16 12:00", tz=NY),
                        freq="5min", inclusive="left")
    idx = idx[idx.hour != 17]
    price = np.where(idx >= pd.Timestamp("2025-04-15 18:00", tz=NY), jump, 1.0)
    price[idx == pd.Timestamp("2025-04-15 15:55", tz=NY)] = 1.002            # a move across the 16:00 boundary
    close = price.astype(float)
    opn = np.r_[1.0, close[:-1]]
    opn[idx == pd.Timestamp("2025-04-15 18:00", tz=NY)] = jump               # the reopen opens at the jump
    return pd.DataFrame({"open": opn, "high": np.maximum(opn, close), "low": np.minimum(opn, close), "close": close,
                         "spread": 1.0}, index=idx)


def test_the_panel_gap_is_the_return_rv_does_not_cover():
    panel = hourly_panel(_fx_five_minute(1.10), FXPIG_INSTRUMENTS["EURUSD"])
    reopen = panel.loc[pd.Timestamp("2025-04-15 18:00", tz=NY)]
    assert reopen["gap"] == pytest.approx(np.log(1.10), rel=1e-12) and reopen["rv"] == 0.0
    assert reopen["ret"] == pytest.approx(np.log(1.10), rel=1e-12)
    inside = panel.loc[pd.Timestamp("2025-04-15 16:00", tz=NY)]                # contiguous with the 15:00 hour
    assert inside["gap"] == 0.0 and inside["rv"] > 0                          # its move back is in rv, not the gap
    assert (panel["gap"].iloc[1:].abs() > 0).sum() == 1
    np.testing.assert_allclose(with_gap(panel)["rv"].iloc[1:], (panel["rv"] + panel["gap"] ** 2).iloc[1:], rtol=1e-15)


def test_a_rebalance_into_a_reopen_and_in_a_continuous_session():
    """Known prices: the weight held before the fill earns the gap, the new weight the rest; variance splits the same
    way; a continuous session is the plain w·ret and w²·rv."""
    idx = pd.date_range("2025-04-15 18:00", periods=6, freq="h", tz="UTC")
    g = np.log(1.10)
    panel = pd.DataFrame({"ret": [np.nan, 0.01, -0.02, g + 0.003, 0.004, -0.001],
                          "gap": [np.nan, 0.0, 0.0, g, 0.0, 0.0],
                          "rv": [1e-6, 2e-6, 3e-6, 4e-6, 5e-6, 6e-6], "hole_var": 0.0, "close": 1.0, "spread": 2.0},
                         index=idx)
    rate = np.full(6, 1e-4)
    path = simulate(panel, np.array([0, 2]), np.array([0.5, 2.0]), rate)       # row 2's decision fills at the reopen
    assert path["pnl"].iloc[3] == pytest.approx(0.5 * g + 2.0 * 0.003, rel=1e-14)
    assert path["var"].iloc[3] == pytest.approx(0.25 * g ** 2 + 4.0 * 4e-6, rel=1e-14)
    assert path["cost"].iloc[3] == pytest.approx(1.5 * 1e-4, rel=1e-14) and path["w"].iloc[3] == 2.0
    assert path["pnl"].iloc[1] == pytest.approx(0.5 * 0.01) and path["var"].iloc[1] == pytest.approx(0.25 * 2e-6)
    assert path["pnl"].iloc[2] == pytest.approx(0.5 * -0.02) and path["cost"].iloc[1] == 0.0       # first build free
    np.testing.assert_allclose(path["pnl"].iloc[4:], 2.0 * panel["ret"].iloc[4:], rtol=1e-15)
    np.testing.assert_allclose(path["var"].iloc[4:], 4.0 * panel["rv"].iloc[4:], rtol=1e-15)
    flat = simulate(panel, np.array([0]), np.array([1.0]), rate)               # unit weight: the book's variance
    np.testing.assert_allclose(flat["var"].iloc[1:], with_gap(panel)["rv"].iloc[1:], rtol=1e-15)


def test_a_move_across_a_missing_bar_inside_a_kept_hour_is_in_the_books_variance():
    """One 5-minute bar missing inside a kept hour (11 of 12) and a 10% jump across it: ``ret`` carries the jump,
    neither ``rv`` nor ``gap`` covers it, ``hole_var`` holds its square, and the book counts it once, in P&L and in
    variance, at the weight held through the hour."""
    bars = _fx_five_minute(1.0)
    hole = pd.Timestamp("2025-04-16 10:30", tz=NY)
    bars = bars.drop(hole)
    bars.loc[bars.index > hole, ["open", "high", "low", "close"]] *= 1.10       # the next bar opens 10% higher
    panel = hourly_panel(bars, FXPIG_INSTRUMENTS["EURUSD"])
    hour = panel.loc[pd.Timestamp("2025-04-16 10:00", tz=NY)]
    g = np.log(1.10)
    assert hour["n_sub"] == 11 and hour["gap"] == 0.0 and hour["rv"] == 0.0
    assert hour["ret"] == pytest.approx(g, rel=1e-12) and hour["hole_var"] == pytest.approx(g ** 2, rel=1e-12)
    assert (panel["hole_var"] > 0).sum() == 1
    k = panel.index.get_loc(pd.Timestamp("2025-04-16 10:00", tz=NY))
    np.testing.assert_allclose(with_gap(panel)["rv"].iloc[1:], (panel["rv"] + panel["gap"] ** 2
                                                                + panel["hole_var"]).iloc[1:], rtol=1e-15)
    path = simulate(panel, np.array([k - 3, k - 1]), np.array([1.0, 2.0]), np.zeros(len(panel)))
    assert path["pnl"].iloc[k] == pytest.approx(2.0 * g, rel=1e-12)
    assert path["var"].iloc[k] == pytest.approx(4.0 * g ** 2, rel=1e-12)


def test_held_positions_split_a_bar_by_time_and_match_the_backtest_fills():
    """Changes at the decision bars' closes are ``simulate``'s fills, to the bit. A change 15 minutes into the bar
    after a gap: the gap at the old weight, the rest split 1/4 and 3/4. A change during a closure fills at the reopen:
    the gap at the old weight, the whole bar at the new one."""
    idx = pd.date_range("2025-04-15 18:00", periods=6, freq="h", tz="UTC")
    g = np.log(1.10)
    panel = pd.DataFrame({"ret": [np.nan, 0.01, -0.02, g + 0.003, 0.004, -0.001],
                          "gap": [np.nan, 0.0, 0.0, g, 0.0, 0.0],
                          "rv": [1e-6, 2e-6, 3e-6, 4e-6, 5e-6, 6e-6], "hole_var": 0.0, "close": 1.0}, index=idx)
    rate = np.full(6, 1e-4)
    w = np.array([0.5, 2.0])
    back = simulate(panel, np.array([0, 2]), w, rate)
    pd.testing.assert_frame_equal(held_book(panel, (idx[[0, 2]] + H).asi8, w, rate), back, check_exact=True)
    split = held_book(panel, np.r_[(idx[0] + H).value, (idx[3] + pd.Timedelta(minutes=15)).value], w, rate)
    assert split["var"].iloc[3] == pytest.approx(0.25 * g ** 2 + (0.25 * 0.25 + 0.75 * 4.0) * 4e-6, rel=1e-14)
    assert split["pnl"].iloc[3] == pytest.approx(0.5 * g + (0.25 * 0.5 + 0.75 * 2.0) * 0.003, rel=1e-12)
    assert split["w"].iloc[3] == 2.0 and split["cost"].iloc[3] == pytest.approx(1.5e-4, rel=1e-14)
    assert split["var"].iloc[2] == pytest.approx(0.25 * 3e-6, rel=1e-14)
    shut = panel.drop(idx[[2]]).set_axis(idx[[0, 1]].append(idx[[3, 4, 5]] + pd.Timedelta(hours=3)))
    during = held_book(shut, np.r_[(idx[0] + H).value, (idx[2] + pd.Timedelta(hours=2)).value], w, np.full(5, 1e-4))
    assert during["var"].iloc[2] == pytest.approx(0.25 * g ** 2 + 4.0 * 4e-6, rel=1e-14)
    assert during["pnl"].iloc[2] == pytest.approx(0.5 * g + 2.0 * 0.003, rel=1e-12)


# -- FIXED_ANNUAL annualises on the schedule ----------------------------------------------------------------------
def test_a_fixed_annual_target_counts_the_scheduled_decisions(synthetic_panels):
    short = {"BTCUSDT": synthetic_panels["BTCUSDT"].loc["2025-02-15":]}       # six weeks of history at the refit
    config = VolConfig(symbols=("BTCUSDT",), book=BookConfig(target=TargetMode.FIXED_ANNUAL, target_annual_vol=0.4))
    targets = VolEngine(config).fit(short, as_of=ANCHOR).state.targets["BTCUSDT"]
    assert targets.variance[Cadence.DAILY] == pytest.approx(0.16 / 365, rel=0.005)
    assert targets.variance[Cadence.WEEKLY] == pytest.approx(0.16 / 52, rel=0.03)


# -- the monitors score only outcomes closed by their time ----------------------------------------------------------
def test_the_monitors_score_only_closed_outcomes(synthetic_panels, synthetic_calendar):
    engine = VolEngine(ridge_config()).fit(synthetic_panels, as_of=ANCHOR, calendar=synthetic_calendar)
    at = pd.Timestamp("2025-04-21 09:05", tz=NY).tz_convert("UTC")              # Monday's 09:00 bar still forming
    closed = {s: p[p.index <= at - H] for s, p in synthetic_panels.items()}
    full = engine.monitor(synthetic_panels, at=at, calendar=synthetic_calendar).flags
    cut = engine.monitor(closed, at=at, calendar=synthetic_calendar).flags
    pd.testing.assert_frame_equal(full, cut)
    assert np.isfinite(full["value"]).all()


# -- a weekly book's decision bars come from the whole week ---------------------------------------------------------
def test_a_weekly_run_that_starts_midweek_waits_for_the_next_week(synthetic_panels):
    wednesday = pd.Timestamp("2025-04-09", tz=NY)
    wf = VolEngine(books_config(Cadence.WEEKLY)).walk_forward(synthetic_panels, wednesday,
                                                              pd.Timestamp("2025-04-25", tz=NY))
    bars = pd.DatetimeIndex(wf.decisions.query("symbol == 'BTCUSDT'")["bar"]).tz_convert(NY)
    assert len(bars) and (bars.dayofweek == 0).all() and bars[0] == pd.Timestamp("2025-04-14 09:00", tz=NY)


# -- a bad value spoils only what reads it ------------------------------------------------------------------------
def test_a_bad_rv_spoils_only_what_reads_it(synthetic_panels):
    panels = dict(synthetic_panels)
    rv = panels["EURUSD"]["rv"].to_numpy().copy()
    rv[panels["EURUSD"].index.searchsorted(pd.Timestamp("2025-06-10", tz="UTC"))] = np.nan     # after the run
    panels["EURUSD"] = panels["EURUSD"].assign(rv=rv)
    engine = VolEngine(books_config()).fit(panels, as_of=ANCHOR)
    assert "EURUSD" in engine.state.fits and "EURUSD" in engine.state.span
    assert len(engine.forecast(panels, at=pd.Timestamp("2025-04-15 14:05", tz="UTC")).frame.query("symbol == 'EURUSD'"))
    wf = VolEngine(books_config()).walk_forward(panels, START, pd.Timestamp("2025-04-20", tz=NY))
    assert "EURUSD" not in wf.forecasts.failed and "EURUSD book" not in wf.forecasts.failed
    inside = rv.copy()
    inside[panels["EURUSD"].index.searchsorted(pd.Timestamp("2024-12-10", tz="UTC"))] = np.nan  # in the window
    state = VolEngine(books_config()).fit({**panels, "EURUSD": panels["EURUSD"].assign(rv=inside)}, as_of=ANCHOR).state
    assert "EURUSD" in state.skipped and "BTCUSDT" in state.fits
    idx = pd.date_range("2025-04-14", periods=400, freq="h", tz="UTC")
    values = np.ones(400)
    values[200] = np.nan
    out = span_sum(values, idx, FXPIG_INSTRUMENTS["BTCUSDT"], Cadence.WEEKLY)
    holds = (idx[:200] + pd.Timedelta(days=7) >= idx[200])
    assert np.isnan(out[:200][holds]).all() and np.isfinite(out[:200][~holds]).all()
    assert np.isfinite(out[200:400 - 169]).all()                             # the spans after it are whole again


def _with_hour(panels: dict, symbol: str, row: int, value, dtype: str = "float64") -> dict:
    """``panels`` with ``symbol``'s ny_hour at ``row`` set to ``value``, the column in ``dtype``."""
    hours = panels[symbol]["ny_hour"].astype(dtype if dtype != "object" else "float64").astype(dtype).copy()
    hours.iloc[row] = value
    return {**panels, symbol: panels[symbol].assign(ny_hour=hours)}


@pytest.mark.parametrize(("value", "dtype"), [(np.nan, "float64"), (pd.NA, "object"), (pd.NA, "Int64")],
                         ids=["float NaN", "object pd.NA", "Int64 pd.NA"])
def test_a_bad_clock_value_fails_only_what_reads_it(synthetic_panels, synthetic_calendar, value, dtype):
    """A missing New York hour in BTCUSDT's latest bar, as float NaN or as pandas NA, fails BTCUSDT alone, with
    ``PanelError``, in ``forecast`` and ``target`` (the ridge's too); one after ``at`` is never read, so the rows at
    ``at`` are unchanged; one in the training window skips the symbol at the refit."""
    at = pd.Timestamp("2025-04-15 14:05", tz="UTC")
    btc = synthetic_panels["BTCUSDT"]
    latest = int(btc.index.searchsorted(at - H, side="right")) - 1
    engine = VolEngine(books_config()).fit(synthetic_panels, as_of=ANCHOR)
    bad = _with_hour(synthetic_panels, "BTCUSDT", latest, value, dtype)
    f, d = engine.forecast(bad, at=at), engine.target(bad, {}, at=at)
    assert set(f.frame["symbol"]) == {"EURUSD"} and isinstance(f.failed["BTCUSDT"], PanelError)
    assert set(d.frame["symbol"]) == {"EURUSD"} and isinstance(d.failed["BTCUSDT"], PanelError)
    ridge = VolEngine(ridge_config()).fit(synthetic_panels, as_of=ANCHOR, calendar=synthetic_calendar)
    rf = ridge.forecast(bad, at=at, calendar=synthetic_calendar)
    assert set(rf.frame["symbol"]) == {"EURUSD"} and isinstance(rf.failed["BTCUSDT"], PanelError)
    later = _with_hour(synthetic_panels, "BTCUSDT", latest + 3, value, dtype)
    pd.testing.assert_frame_equal(engine.forecast(later, at=at).frame, engine.forecast(synthetic_panels, at=at).frame)
    pd.testing.assert_frame_equal(engine.target(later, {}, at=at).frame,
                                  engine.target(synthetic_panels, {}, at=at).frame)
    inside = _with_hour(synthetic_panels, "BTCUSDT", int(btc.index.searchsorted(pd.Timestamp("2024-12-10", tz="UTC"))),
                        value, dtype)
    state = VolEngine(books_config()).fit(inside, as_of=ANCHOR).state
    assert "BTCUSDT" in state.skipped and "EURUSD" in state.fits


def test_bad_clock_values_after_a_bar_never_change_its_ridge_forecast(synthetic_panels, synthetic_calendar):
    """Walk-forward with F2/F3, the panels corrupted from 16 April on (a missing trading day, a pandas NA hour, an
    hour out of range, a missing rv): every forecast of an earlier bar is unchanged, to the bit, and the call never
    stops on them."""
    cut = pd.Timestamp("2025-04-16", tz="UTC")
    btc, eur = synthetic_panels["BTCUSDT"], synthetic_panels["EURUSD"]
    days = btc["day"].to_numpy().copy()
    days[btc.index.searchsorted(cut + pd.Timedelta(days=1, hours=10))] = np.datetime64("NaT")
    rv = eur["rv"].to_numpy().copy()
    rv[eur.index.searchsorted(cut + pd.Timedelta(days=2))] = np.nan
    bad = {"BTCUSDT": btc.assign(day=days), "EURUSD": eur.assign(rv=rv)}
    bad = _with_hour(bad, "EURUSD", int(eur.index.searchsorted(cut + pd.Timedelta(hours=14))), pd.NA, "object")
    bad = _with_hour(bad, "BTCUSDT", int(btc.index.searchsorted(cut + pd.Timedelta(days=2, hours=3))), 99.0)
    run = VolEngine(ridge_config())
    end = pd.Timestamp("2025-04-20", tz=NY)
    want = run.walk_forward(synthetic_panels, ANCHOR, end, calendar=synthetic_calendar).forecasts.frame
    got = run.walk_forward(bad, ANCHOR, end, calendar=synthetic_calendar).forecasts.frame
    before = (want["bar"] < cut).to_numpy()
    assert before.sum() > 1000 and (want.loc[before, "model"] != "har_seasonal").any()
    pd.testing.assert_frame_equal(got[(got["bar"] < cut).to_numpy()].reset_index(drop=True),
                                  want[before].reset_index(drop=True), check_exact=True)


# -- one ridge cutoff, fit-side preprocessing -----------------------------------------------------------------------
@pytest.fixture(scope="module")
def staggered(synthetic_panels):
    """BTCUSDT's history starts eight months after EURUSD's: per-symbol 85/15 splits would cut at different times."""
    return {"EURUSD": synthetic_panels["EURUSD"], "BTCUSDT": synthetic_panels["BTCUSDT"].loc["2024-09-02":]}


def test_every_ridge_member_splits_at_one_cutoff(staggered, synthetic_calendar):
    cutoff = ridge_cutoff(ANCHOR, 12)
    holidays, releases = synthetic_calendar.for_ridge()
    for s, panel in staggered.items():
        inst = FXPIG_INSTRUMENTS[s]
        prep = fit_ridge_prep(panel, inst, ANCHOR, 12, cutoff)
        rows = ridge_rows(panel, prep, inst, ANCHOR, 12, cutoff, {}, holidays, releases)
        work = panel.loc[:ANCHOR - H].iloc[-len(rows.x):].index
        assert len(rows.fit) and len(rows.cal)
        assert (work[rows.fit + inst.bars_per_day] + H <= cutoff).all()        # every fit label closed by the cutoff
        assert (work[rows.cal] >= cutoff).all() and work[rows.cal].min() - cutoff < pd.Timedelta(days=3)


def test_the_ridge_preprocessing_sees_only_the_fit_side(staggered, synthetic_calendar):
    """RV after the cutoff tripled: the ridge profiles, floors and basket profiles are unchanged, and the scaling of the
    inputs and targets too, to rounding (the rolling sums carry rounding from the whole series): all are fitted on the
    fit side only."""
    cutoff = ridge_cutoff(ANCHOR, 12)
    shocked = {s: p.assign(rv=np.where(p.index >= cutoff, 3 * p["rv"], p["rv"])) for s, p in staggered.items()}
    a = VolEngine(ridge_config()).fit(staggered, as_of=ANCHOR, calendar=synthetic_calendar).state
    b = VolEngine(ridge_config()).fit(shocked, as_of=ANCHOR, calendar=synthetic_calendar).state
    assert set(a.ridge_prep) == {"EURUSD", "BTCUSDT"}
    for s in a.ridge_prep:
        assert a.ridge_prep[s].floor_star == b.ridge_prep[s].floor_star
        np.testing.assert_array_equal(a.ridge_prep[s].profile.slot_mean, b.ridge_prep[s].profile.slot_mean)
    for s in a.basket_profiles:
        np.testing.assert_array_equal(a.basket_profiles[s].slot_mean, b.basket_profiles[s].slot_mean)
    for name in ("x_mean", "x_scale", "y_mean", "y_scale"):
        np.testing.assert_allclose(getattr(a.pooled, name), getattr(b.pooled, name), rtol=1e-12, atol=1e-14)
        np.testing.assert_allclose(getattr(a.own["BTCUSDT"], name), getattr(b.own["BTCUSDT"], name), rtol=1e-12,
                                   atol=1e-14)
    gap = with_gap(staggered["EURUSD"])
    w_a = span_window(gap, FXPIG_INSTRUMENTS["EURUSD"], ANCHOR, 12, cutoff)
    w_b = span_window(with_gap(shocked["EURUSD"]), FXPIG_INSTRUMENTS["EURUSD"], ANCHOR, 12, cutoff)
    assert w_a.floor_star == w_b.floor_star
    np.testing.assert_array_equal(w_a.profile.slot_mean, w_b.profile.slot_mean)


# -- the basket is read by rows, live and in walk-forward ----------------------------------------------------------
def test_a_basket_outage_leaves_live_equal_to_walk_forward(synthetic_panels, synthetic_calendar):
    btc = synthetic_panels["BTCUSDT"]
    out = (btc.index >= pd.Timestamp("2025-04-07", tz="UTC")) & (btc.index < pd.Timestamp("2025-04-14", tz="UTC"))
    panels = {"EURUSD": synthetic_panels["EURUSD"], "BTCUSDT": btc[~out]}           # a seven-day BTC outage
    config = ridge_config()
    wf = VolEngine(config).walk_forward(panels, ANCHOR, pd.Timestamp("2025-04-20", tz=NY), calendar=synthetic_calendar)
    bar = pd.Timestamp("2025-04-14 08:00", tz="UTC")                              # eight BTC hours after it
    live = VolEngine(config).fit(panels, as_of=ANCHOR, calendar=synthetic_calendar).forecast(
        panels, at=bar + H + pd.Timedelta(minutes=5), calendar=synthetic_calendar).frame
    want = wf.forecasts.frame.set_index(["symbol", "bar", "horizon"]).sort_index()
    got = live[(live["symbol"] == "EURUSD") & (live["bar"] == bar)].set_index("horizon")
    for hz in ("h1", "h4"):
        assert got.loc[hz, "model"] == "ridge_pooled"
        assert got.loc[hz, "variance"] == pytest.approx(want.loc[("EURUSD", bar, hz), "variance"], rel=1e-12)


# -- a member without a usable smear falls back -----------------------------------------------------------------
def test_a_member_without_a_usable_span_smear_falls_back_to_f1(synthetic_panels, synthetic_calendar):
    """EURUSD is the basket's only member, so its own cross-asset input is empty and its span-ridge rows are never
    complete: no smear for it, and its V3 book uses F1's span model."""
    config = VolConfig(symbols=("EURUSD", "BTCUSDT"), pool=("EURUSD", "BTCUSDT"), basket=("EURUSD",),
                       book={"EURUSD": BookConfig(kind=BookKind.BAND, forecaster=SpanForecaster.RIDGE_POOLED,
                                                  allow_any_class=True)})
    engine = VolEngine(config).fit(synthetic_panels, as_of=ANCHOR, calendar=synthetic_calendar)
    model = engine.state.span_ridge[Cadence.DAILY]
    assert "EURUSD" not in model.smear and all(np.isfinite(v).all() and (v > 0).all() for v in model.smear.values())
    row = engine.target(synthetic_panels, {}, at=pd.Timestamp("2025-04-15 14:05", tz="UTC"),
                        calendar=synthetic_calendar).frame.set_index("symbol").loc["EURUSD"]
    assert row["model"] == "har_seasonal" and "unavailable" in row["reason"] and np.isfinite(row["target_w"])


# -- one malformed panel never stops the others ---------------------------------------------------------------
def test_malformed_panels_fail_only_their_symbol(synthetic_panels):
    engine = VolEngine(books_config()).fit(synthetic_panels, as_of=ANCHOR)
    at = pd.Timestamp("2025-04-15 14:05", tz="UTC")
    bad = {"EURUSD": synthetic_panels["EURUSD"], "BTCUSDT": synthetic_panels["BTCUSDT"].reset_index(drop=True)}
    f = engine.forecast(bad, at=at)
    assert set(f.frame["symbol"]) == {"EURUSD"} and isinstance(f.failed["BTCUSDT"], PanelError)
    d = engine.target(bad, {}, at=at)
    assert set(d.frame["symbol"]) == {"EURUSD"} and isinstance(d.failed["BTCUSDT"], PanelError)
    no_close = {**synthetic_panels, "BTCUSDT": synthetic_panels["BTCUSDT"].drop(columns=["close"])}
    state = VolEngine(books_config()).fit(no_close, as_of=ANCHOR).state
    assert "close" in state.book_skipped["BTCUSDT"] and "BTCUSDT" in state.fits and "EURUSD" in state.span
    never = VolConfig(symbols=("EURUSD",), book=BookConfig(kind=BookKind.BAND, allow_any_class=True,
                                                           skip_exec_hours_ny=tuple(range(24))))
    wf = VolEngine(never).walk_forward(synthetic_panels, START, pd.Timestamp("2025-04-10", tz=NY))
    assert wf.decisions.empty and "EURUSD book" not in wf.forecasts.failed


# -- a 5-minute bucket of finer bars needs 5/6 of them ----------------------------------------------------------
def test_sparse_finer_bars_do_not_make_complete_buckets():
    idx = pd.date_range("2025-04-15 12:00", periods=13, freq="min", tz="UTC")       # minutes 0-12 of the hour
    bars = pd.DataFrame({"open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0}, index=idx)
    assert list(five_minute_bars(bars, "X").index) == [idx[0], idx[0] + FIVE]       # 12:10 holds 3 of 5 minutes
    full = pd.DataFrame({"open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0},
                        index=pd.date_range("2025-04-15 12:00", periods=60, freq="min", tz="UTC"))
    assert len(five_minute_bars(full, "X")) == 12
    thirty = pd.DataFrame({"open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0},
                          index=pd.date_range("2025-04-15 12:00", periods=120, freq="30s", tz="UTC"))
    assert len(five_minute_bars(thirty.drop(thirty.index[[1]]), "X")) == 12        # 9 of 10 half-minutes: kept
    assert len(five_minute_bars(thirty.drop(thirty.index[[1, 2]]), "X")) == 11     # 8 of 10: dropped


def test_a_declared_bar_size_catches_a_feed_that_kept_every_fifth_minute():
    """Every fifth 1-minute bar passes as 5-minute bars when the size is inferred; declared as 1 minute, each bucket
    holds 1 of its 5 minutes and none is kept. Stamps finer than the declared size raise."""
    idx = pd.date_range("2025-04-15 12:00", periods=120, freq="min", tz="UTC")       # Tuesday 08:00-10:00 New York
    full = pd.DataFrame({"open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0}, index=idx)
    fifth = full.iloc[::5]
    one = pd.Timedelta(minutes=1)
    assert len(five_minute_bars(fifth, "X")) == 24 and five_minute_bars(fifth, "X", one).empty
    assert len(five_minute_bars(full, "X", one)) == 24
    with pytest.raises(PanelError, match="finer than the declared"):
        five_minute_bars(full, "X", pd.Timedelta(minutes=5))
    assert len(hourly_panels({"EURUSD": fifth}, FXPIG_INSTRUMENTS)["EURUSD"]) == 2
    with pytest.raises(PanelError, match="5/6"):
        hourly_panels({"EURUSD": fifth}, FXPIG_INSTRUMENTS, bar_size={"EURUSD": one})


# -- an unknown cost stays unknown in the weekly report -----------------------------------------------------------
def test_a_week_that_traded_at_an_unknown_spread_has_no_net():
    idx = pd.date_range("2025-04-14 13:00", periods=24 * 15, freq="h", tz="UTC")
    panel = pd.DataFrame({"ret": 0.0, "gap": 0.0, "rv": 1e-6, "hole_var": 0.0, "close": 1.0}, index=idx)
    rate = np.full(len(idx), 1e-4)
    week_rows = np.arange(0, len(idx), 24 * 7)
    rate[week_rows[1] + 1] = np.nan                                            # week 2's fill has no spread
    path = simulate(panel, week_rows, np.array([1.0, 2.0, 2.0]), rate)
    wk = weekly(path, week_rows, 1.0)
    assert np.isnan(wk["cost"].iloc[1]) and np.isnan(wk["net"].iloc[1])
    rate[week_rows[1] + 1], rate[week_rows[2] + 1] = 1e-4, np.nan             # an unchanged weight costs nothing
    wk = weekly(simulate(panel, week_rows, np.array([1.0, 2.0, 2.0]), rate), week_rows, 1.0)
    assert np.isfinite(wk["net"]).all()


# -- one α recovery rule, live and in walk-forward ----------------------------------------------------------------
def test_a_cold_refit_recovers_alpha_like_walk_forward(synthetic_panels):
    """March 2024 is missing from the release calendar: the cycle's first two anchors cannot fit the ridge, the third
    can. Walk-forward tunes there; a cold live refit at the third skips the failed anchors and tunes there too."""
    months = frozenset(pd.period_range("2023-01", "2026-12", freq="M")) - {pd.Period("2024-03", freq="M")}
    calendar = MarketCalendar(holidays=HolidayDates.standard(2020, 2030),
                              releases=ReleaseCalendar(synthetic_releases(), months))
    config = ridge_config()
    wf = VolEngine(config).walk_forward(synthetic_panels, START, pd.Timestamp("2025-05-10", tz=NY), calendar=calendar)
    st = {s.anchor: s for s in wf.states}
    assert st[START.tz_convert("UTC")].pooled is None and st[ANCHOR].pooled is None and st[A2].pooled is not None
    cold = VolEngine(config).fit(synthetic_panels, as_of=A2, calendar=calendar).state
    np.testing.assert_array_equal(cold.pooled.alpha, st[A2].pooled.alpha)
    np.testing.assert_array_equal(cold.pooled.coef, st[A2].pooled.coef)
    np.testing.assert_array_equal(cold.own["BTCUSDT"].alpha, st[A2].own["BTCUSDT"].alpha)


# -- a schema upgrade: an older previous snapshot is not held, an older latest one raises ---------------------------
def _set_schema(snapshot: Path, version: str) -> None:
    path = snapshot / "state.json"
    header = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps(header | {"schema_version": version}), encoding="utf-8")


def test_a_previous_snapshot_of_an_older_schema_is_not_held(synthetic_panels, tmp_path):
    config = VolConfig(symbols=("BTCUSDT",), book=BookConfig())
    _engine(config, synthetic_panels, START.tz_convert("UTC"), ANCHOR).save(tmp_path)     # one save writes both
    old, new = saved_states(tmp_path)
    assert VolEngine.load(config, tmp_path).previous.anchor == START.tz_convert("UTC")
    _set_schema(old, "1.3")
    upgraded = VolEngine.load(config, tmp_path)
    assert upgraded.state.anchor == ANCHOR and upgraded.previous is None
    with pytest.raises(StateMismatchError):                     # the bar before the anchor needs the previous state
        upgraded.forecast(synthetic_panels, at=ANCHOR + pd.Timedelta(minutes=5))
    assert len(upgraded.forecast(synthetic_panels, at=ANCHOR + pd.Timedelta(hours=1, minutes=5)).frame)
    _set_schema(new, "1.3")
    with pytest.raises(StateVersionError, match="1.3"):
        VolEngine.load(config, tmp_path)
