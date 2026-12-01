"""A regression check that runs everywhere, CI included: F1 walk-forward on seeded synthetic panels against stored
numbers (``snapshots/f1_synthetic.json``, no market data). It catches any change to the maths. The parity tests, which
need the local step 0 fixtures, are what prove the match to the study.

Covered: both next-bar modes, caller closures (a full holiday and an early close), every refit's fitted values, the
aggregate of every forecast and a sample of rows.

After an intended change to the numbers, regenerate and review the diff of the JSON file:
``OKMICH_VOL_REGENERATE=1 pytest ml/tests/volatility/test_regression_snapshot.py``
"""
from __future__ import annotations

import json
import math
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from okmich_quant_ml.volatility import MarketCalendar, NextBars, VolConfig, VolEngine

from .conftest import NY

SNAPSHOT = Path(__file__).parent / "snapshots" / "f1_synthetic.json"
START = pd.Timestamp("2025-03-03", tz=NY)
STEP = 400                                                   # every 400th forecast row is stored in full
RTOL = 1e-9                                                  # well above cross-platform floating point noise
CLOSURES = {"EURUSD": pd.DataFrame({      # a holiday, an overlapping window, an early close mid-hour, a duplicate pause
    "start": pd.to_datetime(["2025-04-17 21:00", "2025-04-18 20:00", "2025-05-23 16:47", "2025-05-06 13:00",
                             "2025-05-06 13:00"], utc=True),
    "end": pd.to_datetime(["2025-04-18 21:00", "2025-04-18 21:30", "2025-05-23 21:00", "2025-05-06 13:06",
                           "2025-05-06 13:06"], utc=True)})}


def _num(x) -> float | None:
    x = float(x)
    return None if math.isnan(x) else x


def _summary(panels: dict[str, pd.DataFrame]) -> dict:
    engine = VolEngine(VolConfig(symbols=tuple(panels)))
    out: dict = {"forecasts": {}, "states": {}}
    for mode in NextBars:
        closures = CLOSURES if mode is NextBars.SCHEDULE else None
        wf = engine.walk_forward(panels, START, next_bars=mode, calendar=MarketCalendar(closures or {}))
        frame = wf.forecasts.frame.sort_values(["symbol", "horizon", "bar"])
        for (s, hz), g in frame.groupby(["symbol", "horizon"], sort=True):
            sample = g.iloc[::STEP]
            out["forecasts"][f"{mode}/{s}/{hz}"] = {
                "rows": len(g), "with_realised": int(g["realised"].notna().sum()),
                "with_surprise": int(g["surprise"].notna().sum()),
                "sum_log_variance": _num(np.log(g["variance"]).sum()),
                "sum_realised": _num(g["realised"].sum()), "sum_surprise": _num(g["surprise"].sum()),
                "sum_expected": _num(g["expected"].sum()),
                "sample": {b.isoformat(): [_num(v), _num(r), _num(u)]
                           for b, v, r, u in zip(sample["bar"], sample["variance"], sample["realised"],
                                                 sample["surprise"])}}
        if mode is NextBars.SCHEDULE:
            for st in wf.states:
                out["states"][st.anchor.isoformat()] = {
                    s: {"floor_raw": f.floor_raw, "floor_star": f.floor_star,
                        "profile": [_num(f.profile.slot_mean.sum()), _num(f.profile.weekday_factor.sum()),
                                    f.profile.week_open_factor],
                        "har": {str(hz): [_num(v) for v in h.beta] + [h.smear] for hz, h in f.har.items()}}
                    for s, f in st.fits.items()}
    return out


def _compact(text: str) -> str:
    """One line per list of numbers, so the snapshot stays small and its diffs readable."""
    return re.sub(r"\[\s+([^\[\]{}]*?)\s+\]", lambda m: "[" + ", ".join(x.strip() for x in m.group(1).split(",")) + "]",
                  text)


def _differences(expected, got, path: str = "") -> list[str]:
    if isinstance(expected, dict) and isinstance(got, dict):
        if expected.keys() != got.keys():
            return [f"{path}: keys {sorted(set(expected) ^ set(got))[:5]} differ"]
        return [d for k in expected for d in _differences(expected[k], got[k], f"{path}/{k}")]
    if isinstance(expected, list) and isinstance(got, list):
        if len(expected) != len(got):
            return [f"{path}: length {len(expected)} != {len(got)}"]
        return [d for i, (e, g) in enumerate(zip(expected, got)) for d in _differences(e, g, f"{path}[{i}]")]
    if expected is None or got is None or isinstance(expected, int) and isinstance(got, int):
        return [] if expected == got else [f"{path}: {expected} != {got}"]
    return [] if math.isclose(expected, got, rel_tol=RTOL, abs_tol=0.0) else [f"{path}: {expected!r} != {got!r}"]


def test_f1_on_synthetic_data_matches_the_snapshot(synthetic_panels):
    got = json.loads(json.dumps(_summary(synthetic_panels)))
    if os.environ.get("OKMICH_VOL_REGENERATE"):
        SNAPSHOT.parent.mkdir(exist_ok=True)
        SNAPSHOT.write_text(_compact(json.dumps(got, indent=1, sort_keys=True)) + "\n", encoding="utf-8")
        pytest.skip(f"regenerated {SNAPSHOT.name}")
    expected = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
    differences = _differences(expected, got)
    assert not differences, f"{len(differences)} values moved, first: {differences[:10]}"
