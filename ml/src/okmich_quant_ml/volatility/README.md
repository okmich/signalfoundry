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
- **Vol targeting.** A book holds the weight w = min(√(σ*² / σ̂²), 3) that keeps a position's variance over the coming
  span at the target σ*², where σ̂² is the span forecast (the next trading day, or the next 7 days) made on the panel
  with the weekend gap added. V1 sizes once a day at the 09:00 New York bar (or once a week, at the week's first) on
  F1's span model; V2 checks every hour on F1's span model and trades only when the target leaves a 20% band around the
  weight held; V3 does the same on the pooled span ridge (B3 inputs plus asset-class dummies). Index and FX bands skip
  the checks whose next bar opens at 18:00 or 19:00 New York (the reopen).
- **Monitors.** Whether the ridge still beats F1, whether the book still delivers its target risk, and whether the
  state is fresh; a ridge that stops earning hands the symbol to F1 until a later refit earns it back.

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
| engine: `fit`, `forecast`, `target`, `walk_forward`, `monitor`, `save`, `load`, F1 fallback | `engine.py` | built; live equals walk-forward to ≤ 1.3e-15 on the fixtures (25 symbols, two refits saved and reloaded) |
| books V1–V3: span models, σ*², decisions, band, cost, weekly yardstick | `books.py` | built; weights and P&L equal the study's to ≤ 2e-13 on all 25 symbols, variance 4e-13, cost 5e-12 (one departure, see Books) |
| monitors and the forecast log | `monitors.py` | built |
| hour clock (each hour's clock fields computed once per process) | `clock.py` | built |

## Recipes

Research (walk-forward, out of sample only):

```python
import pandas as pd
from okmich_quant_ml.volatility import FXPIG_INSTRUMENTS, VolConfig, VolEngine, hourly_panels

from okmich_quant_ml.volatility import ForecastLog, HolidayDates, MarketCalendar, ReleaseCalendar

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
decision = engine.target(panels, held, calendar=calendar)    # held: {symbol: weight now}; trade where decision says
log = ForecastLog(state_dir / "log")
log.append_forecasts(forecast.frame)
log.append_decisions(decision.frame)
report = engine.monitor(panels, calendar=calendar, log=log)  # daily is enough
engine = engine.apply(report)                                # a tripped ridge monitor puts the symbol on F1
engine.save(state_dir)                                       # the pauses are saved next to the state
```

`walk_forward` returns the books as well: `wf.book` (per symbol and bar: weight held, P&L, variance, cost, |Δw|),
`wf.weekly` (per week: realised variance, q, tracking loss, P&L, cost, net, turnover) and `wf.decisions` (every
decision or check, its target, the weight held after it and whether it traded). A book's `trade` is the instruction;
`target_w` is the weight to hold from the next bar.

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
  an index that is not timezone-aware, sorted and unique, or an `rv` that is not finite) fails its symbol with
  `PanelError` in `fit`, `forecast`, `target` and `walk_forward`; a forecast that comes out non-finite (under a week of bars before the bar) is a
  failure too, not a NaN row. The schedule reaches past a long closure (up to 180 days) to the bars a forecast covers.
- **One symbol never stops the others.** A refit fits every symbol it can and names each other one, with the reason, in
  `state.skipped` (no panel, under 4 weeks of training bars, flat prices), and each ridge model it cannot fit in
  `state.ridge_skipped`; `fit` raises `PanelError` only when no symbol can be fitted. `forecast` and `target` return
  the symbols they could serve and map each other one to its error in `failed` (`StaleDataError`, `PanelError`, ...);
  they raise the first symbol's error only when every symbol failed.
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
- **Choosing forecasters.** `forecaster` is keyed by symbol (`{symbol: {horizon: kind}}`, unset horizons are F1);
  any other key raises `ValueError`. Every forecast row carries `variance_f1` (F1's forecast for the row) and
  `variance_ridge` (the configured ridge's, NaN where none could be made).

## Books

- **Config.** `VolConfig(book=...)` takes one `BookConfig` for every symbol, a mapping per symbol, or None (no
  books; the default is V1 daily). `BookConfig(kind, forecaster, cadence, band, cap, target, ...)`: `BookKind.DAILY`
  (V1) or `BookKind.BAND` (V2 with `SpanForecaster.HAR_SEASONAL`, V3 with `SpanForecaster.RIDGE_POOLED`, which needs the
  symbol in the pool). A band book is for index and metal symbols; FX and crypto showed no gain from it and need
  `allow_any_class=True`. The weekly cadence is for daily books only.
- **Span forecast.** σ̂² = Σ S over the span × exp(model) × smear, where S is the gap panel's seasonal profile; the
  span is the next trading day's bars (a day of bars) or the bars opening in the next 7 days, on the schedule live
  and on the next kept rows under `NextBars.PANEL`. F1's span model is OLS on the HAR inputs; the pooled span ridge
  reads B3 (plus the week's release count and a major-release flag for the weekly span) and the class dummies, with α
  tuned on an 85/15 split, then refitted on every training origin. V3 falls back to F1's span model per origin like the
  forecasts do (calendar coverage, basket panels, a paused ridge).
- **Target σ*².** Measured once, at the first refit that books the symbol: the mean span variance over the 12 months
  before it (`TargetMode.TRAILING_12M`), or a fixed annual vol over the decisions per year
  (`TargetMode.FIXED_ANNUAL`). Each later refit carries it from the latest of the two states before it that holds it
  (live: the held states, whichever anchor is refitted) and measures it again only when neither does; walk-forward
  follows the same rule and sizes each window with its own state's σ*². A deployment keeps the σ*² of its first
  refit; a fresh start measures its own.
- **Training spans close by the anchor.** A training origin counts once its whole span has closed by the anchor
  (t + 7 days no later than the last hour closed by it, for the weekly span), never because the panel shows the market
  stayed shut after the anchor. The study counted origins whose week ended while the market was shut across the anchor,
  which it knew from later bars; this is the one departure from the study (HKG50's weekly book after the 2026-05-25
  holiday anchor, weights 6.6e-4 apart; with the study's origins the numbers agree to 5e-15).
- **Decisions.** V1 decides at the 09:00 New York bar (weekdays; every day on crypto), weekly at the first of them in
  the week, and holds between them. A band book checks every hour and trades to the target when |ln(target / held)|
  exceeds the band; a flat or missing position builds at the target. `target` answers at the latest closed bar: `trade`,
  `target_w` (the held weight when not trading), and `reason` (not a decision bar, the reopen, or why the span model is
  not the configured one).
- **Cost and yardstick.** Cost = |Δw| × half the median spread of the bar the trade executes in (the bar after the
  decision), in points, ÷ that bar's close (NaN without a `spread` column, or `BookConfig(spread=...)` in points). The
  weekly yardstick, over the weeks that hold a position from their first bar: q = √(realised weekly variance ÷ σ*²
  (weekly)), the tracking loss (ln q)², P&L, cost, net and turnover.

## Monitors

`engine.monitor(panels, at, calendar, log)` reads the last 13 weeks from the log, or, without one, replays them (the
refits of those weeks, the book sized with the held states' σ*²):

| monitor | value | flags when |
|---|---|---|
| `ridge_still_earning` | 13-week QLIKE of `variance_ridge` over `variance_f1` at 1h | above fx 1.07, index 1.01, metal 0.98, crypto 0.99 |
| `book_on_target` | median weekly q over the last 4 weeks the book held a position | outside fx 0.83-1.06, index 0.79-1.10, metal 0.86-1.12, crypto 0.86-1.05 |
| `state_freshness` | days since the last refit | over 35 (over two refit periods raises `StaleStateError`) |

The thresholds are the class's test-window 95th percentiles and bands from the study. Under `Fallback.AUTO` a tripped
ridge monitor pauses the symbol's ridge (forecasts and the V3 span go to F1, `reason` says so); the ridge is still
computed while paused, so the monitor keeps scoring it, and the pause lifts when a state newer than the one live at the
trip scores at or under the threshold. The thresholds are percentiles of 13-week ratios, so the ridge monitor acts
only when the scored forecasts span at least 12 of the 13 weeks, and the book monitor needs 4 weeks; until then the
action is `wait` and a pause stays as it is. The pauses apply to the live calls (`forecast`, `target`) only:
`walk_forward` ignores them, so a research run never depends on a live engine's monitor. `apply` puts a report's
pauses into the engine and `save` keeps them next to the state (`monitor.json`). A book flag is a prompt to check the
feed and the clock first.
`ForecastLog` keeps one parquet file a month per kind; a row issued again for the same key replaces the earlier one.

## Performance

On the 25 FXPIG symbols: a refit with the default forecasters takes about 1.5 s at an α-tuning anchor (2.5 s with V3
books; a cold start mid-cycle also refits the cycle's first anchor). A live `forecast` with F2 at 1h and 4h takes about
86 ms and a live `target` for V3 books about 86 ms (the spec's gate: 100 ms). A 16-month walk-forward with V3 books
takes about a minute. Each hour's clock fields are computed once per process (`clock.py`), and a live decision adds the
weekend gap only to the rows it reads.

## Tests

`ml/tests/volatility/`. The parity tests read the step 0 fixtures from `OKMICH_VOL_FIXTURES` (default
`D:/data_dump/fixtures/volatility`) and skip when they are absent; the fixtures are not in the repository. The ridge
parity test runs the first four anchors by default and every anchor with `OKMICH_VOL_FULL_PARITY=1`. Everything else
runs on seeded synthetic data everywhere, CI included: causality, live equals walk-forward, the time and state
contracts, the calendar rules and the fallback, the books' decisions, live `target` equal to walk-forward (daily,
weekly and band books), the monitors with a pause and its clear, the forecast log, the hour clock and the causal span
rule, and three regression snapshots: `snapshots/f1_synthetic.json` (17 KB, F1's walk-forward in both next-bar modes
with closures), `snapshots/ridge_synthetic.json` (8 KB, F2 and F3 across two α retunes and three reuses) and
`snapshots/books_synthetic.json` (V3 and weekly V1 on the schedule with closures). After an intended change to the
numbers, regenerate them with
`OKMICH_VOL_REGENERATE=1 pytest ml/tests/volatility/test_regression_snapshot*.py` and review the JSON diff.
