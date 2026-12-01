# okmich_quant_ml.volatility: volatility forecasting and vol targeting

PROMOTED from the lab's volatility forecast horse race (signalfoundry-lab `research/vol_forecast_horse_race`). The
design and its decisions are in the lab's promotion spec, `ideation/vol_forecast_horse_race_promotion.md`.

## What it does

- **Forecasting.** Expected variance for any hourly bar = the clock's seasonal profile × the market's own recent level
  (HAR on deseasonalised realised variance). Outputs per symbol, bar and horizon (1h, 4h, next trading day): the
  forecast `variance`, the bar's `expected` variance from the clock, `rv_star` (realised ÷ expected) and `surprise`
  (realised ÷ the 1-step forecast made a bar earlier).
- **Vol targeting** (books that size positions to a variance target) arrives with a later build step.

## Build stage

| part | module | status |
|---|---|---|
| instruments (25 FXPIG symbols; callers may pass their own) | `instruments.py` | built |
| hourly panel from 5-minute bars, kept-hour rule, New York clock | `panel.py` | built, equals the study's builder |
| seasonal profile | `profile.py` | built |
| release calendar reader and coverage rule | `calendar.py` | built |
| refit grid, training window, next-bar convention | `schedule.py` | built |
| F1 HAR seasonal | `forecasters.py` | built, equals the study to ≤ 1e-12 on all 25 symbols |
| state (`state.json` + `arrays.npz`, no pickle) | `state.py` | built |
| engine: `fit`, `forecast`, `walk_forward`, `save`, `load` | `engine.py` | built for F1 (live, 25 symbols: ~70 ms) |
| B3 inputs, ridge F2 (pooled) and F3 (own symbol) | — | next |
| books V1–V3, monitors, fallback | — | after |

## Recipes

Research (walk-forward, out of sample only):

```python
import pandas as pd
from okmich_quant_ml.volatility import FXPIG_INSTRUMENTS, VolConfig, VolEngine, hourly_panels

panels = hourly_panels(five_min, FXPIG_INSTRUMENTS)          # 5-minute bars per symbol, UTC index
engine = VolEngine(VolConfig(symbols=("EURUSD", "US500")))
wf = engine.walk_forward(panels, start=pd.Timestamp("2025-03-03", tz="America/New_York"))
features = wf.forecasts.features()                           # indexed by available_at: join as-of (backward)
```

Live (refit at the due grid anchor, forecast the latest closed bar from the saved state):

```python
engine = VolEngine.load(config, state_dir)                   # the latest snapshot and the one before it
if (anchor := engine.due_anchor(now)) is not None:
    engine = engine.fit(panels, as_of=anchor)                # keeps the held state as the previous one
    engine.save(state_dir)
forecast = engine.forecast(panels, at=now, closures=closures, emitted=last)   # last: the previous call's result
```

`closures` maps a symbol to its venue's closure windows (columns `start`, `end`, timezone-aware): holidays and early
closes, which the caller knows in advance. A first live start fits the anchor before the due one as well, because the
bar that closes at an anchor is forecast by the earlier state.

## Conventions

- **Bars and time.** A bar is stamped at its open in UTC and closes an hour later. `fit(as_of)` reads only bars closed
  by `as_of`; `forecast(at)` forecasts from the latest bar closed by `at` (`at=None` takes every panel row as closed).
  A forecast made with bar t has `available_at` = t + 1 h. `features()` is sorted by `available_at` across symbols for
  `pd.merge_asof(..., by="symbol")`.
- **Units.** `variance` is the sum of squared hourly log returns expected over the horizon (not annualised).
- **Refits.** Every 28 days at Monday 00:00 New York on the grid 2025-03-03 + 28k days, on the 12 months before the
  anchor.
- **Which state.** The forecast for bar t uses the state of the latest anchor at or before t, in live and walk-forward
  alike. The engine holds the live state and the one before it. A state anchored after the bar raises
  `StateMismatchError`, and so does one fitted under another config or instrument definition (the config digest covers
  the instruments). A state older than 56 days at the decision time raises `StaleStateError`.
- **Next bars.** Live and research use the instrument's trading schedule less the caller's closures
  (`NextBars.SCHEDULE`); an hour with under 50 open minutes leaves the schedule. `NextBars.PANEL` reproduces the
  study's convention (the next kept rows) and is for parity checks in `walk_forward` only. Training targets are the
  next h kept rows in both modes: V and S are summed over the same rows, so the ratio the HAR fits is consistent.
- **Outcomes.** `walk_forward` adds `realised`, V_{t,h} over the bars the forecast covers: the next h scheduled bars,
  NaN when one of them is missing from the panel (a thin hour, or a closure the caller did not pass), or the next h
  kept rows under `NextBars.PANEL`. Live forecasts carry no outcome.
- **Surprise.** RV_t over the 1-step forecast actually issued at the previous kept bar; NaN when that forecast was for
  another bar (its `next_bar`, the first bar a forecast covers, is not t) or none was issued. Live reads it from
  `emitted` (the previous call, or the forecast log after a restart), so a closure learned afterwards cannot rewrite it;
  a symbol missing from `emitted` recomputes it from the state live for that bar. `walk_forward` also fits the anchor
  before its first window, only to issue that forecast for its first bar.
- **State files.** One folder per anchor, written to a hidden temporary folder and renamed into place, so a reader
  sees a complete snapshot or none. Fitted arrays and mappings are read-only.

## Tests

`ml/tests/volatility/`. The parity tests read the step 0 fixtures from `OKMICH_VOL_FIXTURES` (default
`D:/data_dump/fixtures/volatility`) and skip when they are absent; the fixtures are not in the repository. Everything
else runs on seeded synthetic data everywhere, CI included: causality, live equals walk-forward, the time and state
contracts, and a regression snapshot (`snapshots/f1_synthetic.json`, 17 KB) of F1's walk-forward in both next-bar modes
with closures. After an intended change to the numbers, regenerate it with
`OKMICH_VOL_REGENERATE=1 pytest ml/tests/volatility/test_regression_snapshot.py` and review the JSON diff.
