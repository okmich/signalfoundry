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
| engine: `fit`, `forecast`, `walk_forward`, `save`, `load` | `engine.py` | built for F1 |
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

Live (refit at the due grid anchor, forecast each closed bar from the saved state):

```python
engine = VolEngine.load(config, state_dir)
if (anchor := engine.due_anchor(now)) is not None:
    engine = engine.fit(panels, as_of=anchor)
    engine.save(state_dir)
forecast = engine.forecast(panels)
```

## Conventions

- A bar is stamped at its open in UTC; a forecast made with bar t's data has `available_at` = t + 1 h.
- `variance` is the sum of squared hourly log returns expected over the horizon (not annualised).
- Refits: every 28 days at Monday 00:00 New York on the grid 2025-03-03 + 28k days, on the 12 months before the anchor.
- Next bars: live and research use the instrument's trading schedule (`NextBars.SCHEDULE`). `NextBars.PANEL` reproduces
  the study's convention (the next kept rows) and is for parity checks in `walk_forward` only. Venue holiday closures
  are not in the schedule yet, so the bar before such a closure is forecast as a normal scheduled hour.

## Tests

`ml/tests/volatility/`. The parity tests read the step 0 fixtures from `OKMICH_VOL_FIXTURES` (default
`D:/data_dump/fixtures/volatility`) and skip when they are absent; the causality, live-equals-walk-forward and state
tests run on synthetic data everywhere.
