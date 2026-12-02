"""The books' regression check that runs everywhere, CI included: walk-forward books on seeded synthetic panels and a
synthetic calendar against stored numbers (``snapshots/books_synthetic.json``, no market data). EURUSD runs V3 (the
pooled span ridge, hourly checks, 20% band, reopen hours skipped) and BTCUSDT V1 weekly, on the schedule with caller
closures; the stored numbers are every state's targets and span models, the aggregates of the decisions, the bar path
and the weekly yardstick, and a sample of decisions.

After an intended change to the numbers, regenerate and review the diff of the JSON file:
``OKMICH_VOL_REGENERATE=1 pytest ml/tests/volatility/test_regression_snapshot_books.py``
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

from okmich_quant_ml.volatility import (BookConfig, BookKind, Cadence, MarketCalendar, NextBars, SpanForecaster,
                                        VolConfig, VolEngine)

from .test_regression_snapshot import CLOSURES, START, _compact, _differences, _num
from .test_ridge import ridge_config

SNAPSHOT = Path(__file__).parent / "snapshots" / "books_synthetic.json"
SAMPLE = 60                                                    # every 60th decision is stored in full


def books_snapshot_config() -> VolConfig:
    base = ridge_config()
    return VolConfig(symbols=base.symbols, pool=base.pool, basket=base.basket, forecaster=base.forecaster,
                     book={"EURUSD": BookConfig(kind=BookKind.BAND, forecaster=SpanForecaster.RIDGE_POOLED,
                                                allow_any_class=True),
                           "BTCUSDT": BookConfig(cadence=Cadence.WEEKLY)})


def _summary(panels: dict, calendar: MarketCalendar) -> dict:
    calendar = MarketCalendar(CLOSURES, calendar.holidays, calendar.releases)
    wf = VolEngine(books_snapshot_config()).walk_forward(panels, START, next_bars=NextBars.SCHEDULE,
                                                         calendar=calendar)
    out: dict = {"failed": sorted(wf.forecasts.failed), "books": {}, "states": {}}
    for s, d in wf.decisions.groupby("symbol", sort=True):
        bars, weeks = wf.book[wf.book["symbol"] == s], wf.weekly[wf.weekly["symbol"] == s]
        sample = d.iloc[::SAMPLE]
        out["books"][s] = {
            "decisions": len(d), "trades": int(d["trade"].sum()), "ridge": int((d["model"] == "ridge_pooled").sum()),
            "sum_log_forecast": _num(np.log(d["forecast"]).sum()), "sum_log_target": _num(np.log(d["target_w"]).sum()),
            "sum_held": _num(d["held_w"].sum()), "bars": len(bars), "sum_pnl": _num(bars["pnl"].sum()),
            "sum_var": _num(bars["var"].sum()), "sum_cost": _num(bars["cost"].sum()), "weeks": len(weeks),
            "sum_q": _num(weeks["q"].sum()), "sum_loss": _num(weeks["loss"].sum()),
            "sample": {b.isoformat(): [_num(f), _num(t), _num(h)] for b, f, t, h in
                       zip(sample["bar"], sample["forecast"], sample["target_w"], sample["held_w"])}}
    for st in wf.states:
        out["states"][st.anchor.isoformat()] = {
            "targets": {s: {str(c): _num(v) for c, v in t.variance.items()} for s, t in sorted(st.targets.items())},
            "span_har": {s: {str(c): [_num(b) for b in h.beta] + [_num(h.smear)] for c, h in f.har.items()}
                         for s, f in sorted(st.span.items())},
            "span_ridge": {str(c): {"alpha": [float(a) for a in m.alpha], "coef_sum": _num(m.coef.sum()),
                                    "smear": {s: _num(v[0]) for s, v in sorted(m.smear.items())}}
                           for c, m in st.span_ridge.items()}}
    return out


def test_books_on_synthetic_data_match_the_snapshot(synthetic_panels, synthetic_calendar):
    got = json.loads(json.dumps(_summary(synthetic_panels, synthetic_calendar)))
    if os.environ.get("OKMICH_VOL_REGENERATE"):
        SNAPSHOT.parent.mkdir(exist_ok=True)
        SNAPSHOT.write_text(_compact(json.dumps(got, indent=1, sort_keys=True)) + "\n", encoding="utf-8")
        pytest.skip(f"regenerated {SNAPSHOT.name}")
    expected = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
    differences = _differences(expected, got)
    assert not differences, f"{len(differences)} values moved, first: {differences[:10]}"
