"""The F2/F3 regression check that runs everywhere, CI included: ridge walk-forward on seeded synthetic panels and a
synthetic calendar against stored numbers (``snapshots/ridge_synthetic.json``, no market data). The run covers two α
retunes (grid anchors 0 and 3) and three reuses, caller closures, the pooled fit and an own-symbol fit; the stored
numbers are every refit's α, coefficients and smears, the aggregate of every forecast and a sample of rows.

After an intended change to the numbers, regenerate and review the diff of the JSON file:
``OKMICH_VOL_REGENERATE=1 pytest ml/tests/volatility/test_regression_snapshot_ridge.py``
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

from okmich_quant_ml.volatility import MarketCalendar, NextBars, VolEngine

from .test_regression_snapshot import CLOSURES, START, STEP, _compact, _differences, _num
from .test_ridge import ridge_config

SNAPSHOT = Path(__file__).parent / "snapshots" / "ridge_synthetic.json"


def _summary(panels: dict, calendar: MarketCalendar) -> dict:
    calendar = MarketCalendar(CLOSURES, calendar.holidays, calendar.releases)
    wf = VolEngine(ridge_config()).walk_forward(panels, START, next_bars=NextBars.SCHEDULE, calendar=calendar)
    out: dict = {"forecasts": {}, "states": {}}
    frame = wf.forecasts.frame.sort_values(["symbol", "horizon", "bar"])
    for (s, hz), g in frame.groupby(["symbol", "horizon"], sort=True):
        sample = g.iloc[::STEP]
        out["forecasts"][f"{s}/{hz}"] = {
            "rows": len(g), "ridge_rows": int((g["model"] != "har_seasonal").sum()),
            "sum_log_variance": _num(np.log(g["variance"]).sum()), "sum_surprise": _num(g["surprise"].sum()),
            "sample": {b.isoformat(): [_num(v), _num(u)] for b, v, u in zip(sample["bar"], sample["variance"],
                                                                              sample["surprise"])}}
    for st in wf.states:
        models = {"pooled": st.pooled, **{f"own/{s}": m for s, m in st.own.items()}}
        out["states"][st.anchor.isoformat()] = {
            "refit_index": st.refit_index,
            **{k: {"alpha": [float(a) for a in m.alpha], "coef_sum": [_num(c) for c in m.coef.sum(axis=1)],
                   "intercept": [_num(c) for c in m.intercept],
                   "smear": {s: [_num(v) for v in sm] for s, sm in sorted(m.smear.items())}}
               for k, m in models.items()}}
    return out


def test_ridge_on_synthetic_data_matches_the_snapshot(synthetic_panels, synthetic_calendar):
    got = json.loads(json.dumps(_summary(synthetic_panels, synthetic_calendar)))
    if os.environ.get("OKMICH_VOL_REGENERATE"):
        SNAPSHOT.parent.mkdir(exist_ok=True)
        SNAPSHOT.write_text(_compact(json.dumps(got, indent=1, sort_keys=True)) + "\n", encoding="utf-8")
        pytest.skip(f"regenerated {SNAPSHOT.name}")
    expected = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
    differences = _differences(expected, got)
    assert not differences, f"{len(differences)} values moved, first: {differences[:10]}"
