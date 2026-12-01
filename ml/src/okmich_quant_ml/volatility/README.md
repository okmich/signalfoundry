# okmich_quant_ml.volatility: volatility forecasting and vol targeting

PROMOTED from the lab's volatility forecast horse race (signalfoundry-lab `research/vol_forecast_horse_race`). The
design and its decisions are in the lab's promotion spec, `ideation/vol_forecast_horse_race_promotion.md`.

## What it does

- **Forecasting.** Expected variance for any hourly bar = the clock's seasonal profile × the market's own recent level
  (HAR on deseasonalised realised variance). Outputs per symbol, bar and horizon (1h, 4h, next trading day): the
  forecast `variance`, the bar's `expected` variance from the clock, `rv_star` (realised ÷ expected) and `surprise`
  (realised ÷ the 1-step forecast made a bar earlier).
- **Vol targeting** (books that size positions to a variance target) arrives with a later build step.

## Inputs

- **Bars:** OHLC of 5 minutes or finer, per symbol, from any source (MT5, Binance, IB, ...). `spread` and `volume` are
  used when present and are optional; finer bars are aggregated to 5 minutes; coarser bars are refused, because an
  hour's realised variance needs returns inside the hour.
- **Time:** stamps in the source's own time. Timezone-aware stamps (any zone) are read as they are; naive broker or
  system stamps need `utc_offset`, the hours they run ahead of UTC (`hourly_panels(..., utc_offset=2)`,
  `VolConfig(..., utc_offset=2)` for the times passed to the engine). Without it, stamps are read as UTC. A server on
  New York time (MT5 "New York close") is New York + N h, so its UTC offset moves at each US daylight-saving switch:
  a live caller reads the broker's current offset each cycle; history is converted per bar (for FXPIG,
  `okmich_quant_utils.ohlc_audit`'s profile clock) or passed timezone-aware.
- **Sessions:** the trading day, the week, the roll hour, the session buckets and the cash sessions are
  `okmich_quant_core.market_session`'s, one definition for every asset class and venue (UTC in and out; New York,
  London and Tokyo daylight saving inside).
- **Clock guard:** a wrong offset fails loudly instead of shifting every hour. `ClockError` when a non-crypto bar falls
  in the weekend close (Friday 17:00 to Sunday 17:00 New York), or when index or metal bars fill the roll hour
  (17:00-18:00 New York, the CME daily break) on most days; the message names the offset that fits. Known bad windows
  go in `drops`.
- **Calendars** come from the caller: venue closures (`closures`, for FXPIG from `ohlc_audit`'s profile) and the
  release calendar.

## Build stage

| part | module | status |
|---|---|---|
| instruments (25 FXPIG symbols; callers may pass their own) | `instruments.py` | built |
| hourly panel: bars of 5 min or finer, any source and offset, clock guard | `panel.py` | built, equals the study's builder |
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

panels = hourly_panels(bars, FXPIG_INSTRUMENTS)              # aware stamps, or naive with utc_offset=...
engine = VolEngine(VolConfig(symbols=("EURUSD", "US500")))
wf = engine.walk_forward(panels, start=pd.Timestamp("2025-03-03", tz="America/New_York"))
features = wf.forecasts.features()                           # indexed by available_at: join as-of (backward)
```

Live (refit at the due grid anchor, forecast the latest closed bar from the saved state):

```python
offset = broker_utc_offset()                                 # hours the broker's stamps run ahead of UTC, now
config = VolConfig(symbols=symbols, utc_offset=offset)
panels = hourly_panels(bars, instruments, utc_offset=offset)
engine = VolEngine.load(config, state_dir)                   # the latest snapshot and the one before it
if (anchor := engine.due_anchor()) is not None:              # default now: the system clock
    engine = engine.fit(panels, as_of=anchor)                # keeps the held state as the previous one
    engine.save(state_dir)
forecast = engine.forecast(panels, closures=closures, emitted=last)   # at: now; last: the previous call's result
```

`closures` maps a symbol to its venue's closure windows (columns `start`, `end`, timezone-aware): holidays and early
closes, which the caller knows in advance. A first live start fits the anchor before the due one as well, because the
bar that closes at an anchor is forecast by the earlier state.

## Conventions

- **Bars and time.** Inside the toolkit a bar is stamped at its open in UTC and closes an hour later; every output
  time is timezone-aware UTC (`tz_convert` to any zone). `fit(as_of)` reads only bars closed by `as_of`;
  `forecast(at)` forecasts from the latest bar closed by `at` (default: the system clock). A forecast made with bar t
  has `available_at` = t + 1 h. `features()` is sorted by `available_at` across symbols for
  `pd.merge_asof(..., by="symbol")`.
- **Stale feed.** A symbol fails with `StaleDataError` when more than `max_missing_hours` (default 2) scheduled hours
  have closed since its latest bar: the feed has stopped. A weekend or a passed closure is not a missing hour.
- **One symbol never stops the others.** A refit fits every symbol it can and names each other one, with the reason, in
  `state.skipped` (no panel, under 4 weeks of training bars, flat prices); `fit` raises `PanelError` only when no
  symbol can be fitted. `forecast` returns the symbols it could forecast and maps each other one to its error in
  `failed` (`StaleDataError`, `PanelError`, ...); it raises the first symbol's error only when every symbol failed.
  `walk_forward` names a symbol it never forecast in `forecasts.failed`.
- **Units.** `variance` is the sum of squared hourly log returns expected over the horizon (not annualised).
- **Refits.** Every 28 days at Monday 00:00 New York on the grid `anchor_origin` + 28k days (default 2025-03-03, the
  study's), on the 12 months before the anchor.
- **Which state.** The forecast for bar t uses the state of the latest anchor at or before t, in live and walk-forward
  alike. The engine holds the live state and the one before it: `fit` keeps the two latest anchors among those and the
  new fit (after the held state, the held state becomes the previous one; at a held anchor, the new fit replaces it;
  between the two, it replaces the previous one; before both, `ValueError`). A symbol whose bar no held state was live
  for fails with `StateMismatchError`, and one whose state is older than 56 days at the decision time with
  `StaleStateError`. Attaching a state fitted under another config or instrument definition raises
  `StateMismatchError` (the config digest covers the instruments).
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
