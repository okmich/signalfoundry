# okmich_quant_ml.volatility: volatility forecasting and vol targeting

PROMOTED from the lab's volatility forecast horse race (signalfoundry-lab `research/vol_forecast_horse_race`). The
design and its decisions are in the lab's promotion spec, `ideation/vol_forecast_horse_race_promotion.md`.

## What it does

- **Forecasting.** Expected variance for any hourly bar = the clock's seasonal profile × a model of the market's own
  level on deseasonalised realised variance. Three forecasters: F1, HAR seasonal (three HAR inputs, OLS); F2, a ridge on
  the 42 B3 inputs pooled over the 25 pool symbols with asset-class dummies; F3, the same ridge on one symbol. B3 adds
  to HAR the session calendar of the next bar, the session state so far, semivariances, jumps, HARQ, Parkinson, the
  scheduled releases ahead and a cross-asset factor. Outputs per symbol, bar and horizon (1h, 4h, next trading day):
  the forecast `variance`, the bar's `expected` variance from the clock, `rv_star` (realised ÷ expected), `surprise`
  (realised ÷ the 1-step forecast made a bar earlier), and the `model` that produced it.
- **Vol targeting** (books that size positions to a variance target) arrives with a later build step.

## Inputs

- **Bars:** OHLC of 5 minutes or finer, per symbol, from any source (MT5, Binance, IB, ...). `spread` and `volume` are
  used when present and are optional; finer bars are aggregated to 5 minutes; coarser bars are refused, because an
  hour's realised variance needs returns inside the hour. A bar with an impossible price (non-finite or non-positive
  OHLC, or a high below the low) is dropped before the hours are formed; prices are never edited.
- **Time:** every stamp is read by its own timezone, so the offset comes from the data (any zone; naive stamps are
  taken as UTC). The stamps must carry their true timezone. MT5 bar times are the server's clock with no timezone, and
  a "New York close" server runs New York time plus a fixed number of hours (ICMarkets + 7: UTC+2 in winter, UTC+3 in
  summer), so a single label such as `+02:00` is an hour wrong from March to November. Such bars get their true time
  first. For a broker profiled in `okmich_quant_utils.ohlc_audit`, whose clock also records past changes of the shift
  (FXPIG: + 7, + 9 from 2024-06-05, ...), `get_profile("FXPIG-Server").clock.to_utc(raw.index, symbol)` does it.
- **Sessions:** the trading day, the week, the roll hour, the session buckets and the cash sessions are
  `okmich_quant_core.market_session`'s, one definition for every asset class and venue (UTC in and out; New York,
  London and Tokyo daylight saving inside).
- **Clock guard:** a wrong timezone fails loudly instead of shifting every hour. `ClockError` when a non-crypto bar
  falls in the weekend close (Friday 17:00 to Sunday 17:00 New York), or when index or metal bars fill the roll hour
  (17:00-18:00 New York, the CME daily break) on most days; the message says how many hours off the stamps run. Known
  bad windows go in `drops`, which are removed first: a broker clock break whose two clocks interleave (FXPIG
  2026-11-20) converts to duplicated, unsorted stamps and passes only with its window in `drops`.
- **Calendar:** everything known in advance comes from the caller as one `MarketCalendar`: per-symbol venue closures
  (for FXPIG from `ohlc_audit`'s profile), the holiday dates of NYSE, England and Japan (`HolidayDates.standard()`,
  the study's `holidays` calendars) and the release calendar (`ReleaseCalendar.from_files` on signalfoundry's
  `economic_events.parquet` and `high_impact_news.parquet`). Closures take hours out of the schedule; holidays are
  ridge inputs for symbols that keep trading. F1 needs only the closures. Closures are what is known in advance; an
  unscheduled outage is not one (the profile leaves it out unless asked), so walk-forward sees it as missing bars, as
  live does.
- **Panels the ridge reads:** a ridge forecast needs the symbol's bars and the latest bars of the factor basket (the 8
  study symbols); a refit needs the 12 months before the anchor for the configured symbols, the basket and, for F2,
  the pool, and a first refit off the α cycle needs 12 months before the cycle's first anchor (see Ridge).

## Build stage

| part | module | status |
|---|---|---|
| instruments (25 FXPIG symbols; callers may pass their own) | `instruments.py` | built |
| hourly panel: bars of 5 min or finer, any source and timezone, clock guard | `panel.py` | built, equals the study's builder |
| seasonal profile | `profile.py` | built |
| calendar: closures, holiday dates, releases, coverage and fetched-month rules | `calendar.py` | built |
| refit grid, training window, next-bar convention | `schedule.py` | built |
| F1 HAR seasonal | `forecasters.py` | built, equals the study to ≤ 1e-12 on all 25 symbols |
| state (`state.json` + `arrays.npz`, no pickle) | `state.py` | built |
| B3 inputs (42), cross-asset factor | `inputs.py` | built, every column equals the study's to ≤ 1e-10 |
| F2 (pooled ridge) and F3 (own ridge), α tuning | `forecasters.py` | built, equal the study to ≤ 1e-12 on all 25 symbols |
| engine: `fit`, `forecast`, `walk_forward`, `save`, `load`, F1 fallback | `engine.py` | built (see Performance) |
| books V1–V3, monitors | — | next |

## Recipes

Research (walk-forward, out of sample only):

```python
import pandas as pd
from okmich_quant_ml.volatility import FXPIG_INSTRUMENTS, VolConfig, VolEngine, hourly_panels

from okmich_quant_ml.volatility import HolidayDates, MarketCalendar, ReleaseCalendar

panels = hourly_panels(bars, FXPIG_INSTRUMENTS)              # stamps with their true timezone; all 25 for F2
calendar = MarketCalendar(closures=closures, holidays=HolidayDates.standard(),
                          releases=ReleaseCalendar.from_files(economic_events_path, high_impact_news_path))
engine = VolEngine(VolConfig.default(("EURUSD", "US500", "BTCUSDT")))      # F2/F3 at 1h and 4h, F1 next day
wf = engine.walk_forward(panels, start=pd.Timestamp("2025-03-03", tz="America/New_York"), calendar=calendar)
features = wf.forecasts.features()                           # indexed by available_at: join as-of (backward)
```

Live (refit at the due grid anchor, forecast the latest closed bar from the saved state):

```python
config = VolConfig.default(symbols)
panels = hourly_panels(bars, instruments)                    # stamps with their true timezone
engine = VolEngine.load(config, state_dir)                   # the latest snapshot and the one before it
if (anchor := engine.due_anchor()) is not None:              # default now: the system clock
    engine = engine.fit(panels, as_of=anchor, calendar=calendar)   # keeps the held state as the previous one
    engine.save(state_dir)                                   # also a previous state this engine fitted
forecast = engine.forecast(panels, calendar=calendar, emitted=last)   # at: now; last: the previous call's result
```

`calendar.closures` maps a symbol to its venue's closure windows (columns `start`, `end`, timezone-aware): holidays and
early closes, which the caller knows in advance; it covers at least the next two weeks. Rebuild the two release files
(`fetch-economic-events`, `fetch-news-calendar`) at least weekly. A first live start fits the anchor before the due one
as well, because the bar that closes at an anchor is forecast by the earlier state; one `save` then writes both.

## Conventions

- **Bars and time.** Inside the toolkit a bar is stamped at its open in UTC and closes an hour later; every output
  time is timezone-aware UTC (`tz_convert` to any zone). `fit(as_of)` reads only bars closed by `as_of`;
  `forecast(at)` forecasts from the latest bar closed by `at` (default: the system clock). A forecast made with bar t
  has `available_at` = t + 1 h. `features()` is sorted by `available_at` across symbols for
  `pd.merge_asof(..., by="symbol")`.
- **Stale feed.** A symbol fails with `StaleDataError` when more than `max_missing_hours` (default 2) scheduled hours
  have closed since its latest bar: the feed has stopped. A weekend or a passed closure is not a missing hour.
- **Unusable inputs fail the symbol.** A panel that is missing, empty or malformed (without the columns F1 or B3 read,
  or an index that is not timezone-aware, sorted and unique) fails its symbol with `PanelError` in `fit`,
  `forecast` and `walk_forward`; a forecast that comes out non-finite (under a week of bars before the bar) is a
  failure too, not a NaN row. The schedule reaches past a long closure (up to 180 days) to the bars a forecast covers.
- **One symbol never stops the others.** A refit fits every symbol it can and names each other one, with the reason, in
  `state.skipped` (no panel, under 4 weeks of training bars, flat prices), and each ridge model it cannot fit in
  `state.ridge_skipped`; `fit` raises `PanelError` only when no symbol can be fitted. `forecast` returns the symbols it could forecast and maps each other one to its error in
  `failed` (`StaleDataError`, `PanelError`, ...); it raises the first symbol's error only when every symbol failed.
  `walk_forward` names a symbol without a panel, with an empty one or never forecast in `forecasts.failed`.
- **Units.** `variance` is the sum of squared hourly log returns expected over the horizon (not annualised).
- **Refits.** Every 28 days at Monday 00:00 New York on the grid `anchor_origin` + 28k days (default 2025-03-03, the
  study's), on the 12 months before the anchor. A ridge refit needs the calendar's holidays and releases (every
  training month fetched) and the basket panels, and, for F2, the pool panels: `CalendarCoverageError` or `PoolError`
  otherwise. A pool or basket symbol with 4 weeks of training bars or fewer is left out.
- **Ridge (F2, F3).** One ridge per horizon on inputs standardised on the fit rows; training origins end a trading day
  before the anchor, the last 15% calibrate the smear (per symbol) and pick α from {0.1, 1, 10, 100, 1000} by QLIKE.
  α is tuned at every third grid anchor (`retune_every`) and reused until the next. Each model takes its α from the
  first anchor of the cycle at which it was fitted; a run or live engine that starts mid-cycle refits the cycle's
  earlier anchors to find them, so an anchor's α never depends on where the run started. Such a start therefore needs
  panels and fetched release months reaching 12 months before the cycle's first anchor (up to 12 months and 8 weeks
  before the anchor fitted), not only 12 months before it. A missing input counts as
  its fit mean. Inputs about the next bars use the trading schedule (live) or, in training and under
  `NextBars.PANEL`, the next kept rows.
- **Fallback.** With `Fallback.AUTO` (default) a ridge horizon falls back to F1 when the release calendar does not
  reach past the origin's next trading day or a month its inputs read was not fetched (`CalendarCoverageError`,
  decided per origin, so a longer run never changes earlier forecasts and `emitted` feeds only the surprise), when a
  basket panel is missing, empty or malformed (`PoolError`) or when the state holds no ridge model of that kind for the symbol (an F3 gap leaves
  the symbol's F2 horizons on F2); `model` then says `har_seasonal` and `reason` why. `Fallback.RAISE` fails the symbol
  instead. In `walk_forward` under `Fallback.AUTO` a ridge refit that fails on the calendar or the pool is recorded in
  the state and that window falls back to F1; `fit` always raises those errors. A release month counts as fetched when the
  ForexFactory file holds a row in it (that source is fetched a month per request); the five monthly releases alone
  would fail genuine months such as the 2025 US shutdown.
- **Which state.** The forecast for bar t uses the state of the latest anchor at or before t, in live and walk-forward
  alike. The engine holds the live state and the one before it: `fit` keeps the two latest anchors among those and the
  new fit (after the held state, the held state becomes the previous one; at a held anchor, the new fit replaces it;
  between the two, it replaces the previous one; before both, `ValueError`). A symbol whose bar no held state was live
  for fails with `StateMismatchError`, and one whose state is older than two refit periods (56 days on the default
  grid) at the decision time with `StaleStateError`; walk-forward never uses a state older than one period. Attaching a state fitted under another config or instrument definition raises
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
  sees a complete snapshot or none; `load` lists again when a concurrent save removed the version it picked. Fitted
  arrays and mappings are read-only.
- **Cross-asset factor.** The mean ln RV* of the basket symbols that have a bar at that hour: a closed or stale basket
  symbol simply drops out, identically in live and walk-forward. A refit reads the basket only up to the bars closed
  by its `as_of`.

## Performance

A refit of F1, F2 and F3 over the 25 FXPIG symbols takes about 16 s. A live `forecast` for 25 symbols takes about 70 ms
with F1 only and about 1.8 s with the default ridge config, above the spec's 100 ms gate; the live path's step brings
the ridge inputs of the latest bar to that budget.

## Tests

`ml/tests/volatility/`. The parity tests read the step 0 fixtures from `OKMICH_VOL_FIXTURES` (default
`D:/data_dump/fixtures/volatility`) and skip when they are absent; the fixtures are not in the repository. The ridge
parity test runs the first four anchors by default and every anchor with `OKMICH_VOL_FULL_PARITY=1`. Everything else
runs on seeded synthetic data everywhere, CI included: causality, live equals walk-forward, the time and state
contracts, the calendar rules and the fallback, and two regression snapshots: `snapshots/f1_synthetic.json` (17 KB,
F1's walk-forward in both next-bar modes with closures) and `snapshots/ridge_synthetic.json` (8 KB, F2 and F3 across
two α retunes and three reuses). After an intended change to the numbers, regenerate them with
`OKMICH_VOL_REGENERATE=1 pytest ml/tests/volatility/test_regression_snapshot*.py` and review the JSON diff.
