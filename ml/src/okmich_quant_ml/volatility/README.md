# okmich_quant_ml.volatility: volatility forecasting and vol targeting

Volatility forecasts for hourly bars, vol-targeting books that size a position to a target risk, and the monitors
that watch both, in one engine for research (walk-forward) and live use.

## What it does

- **Forecasting.** Expected variance for any hourly bar = the clock's seasonal profile × a model of the market's own
  level on deseasonalised realised variance. Three forecasters: F1, HAR seasonal (three HAR inputs, OLS); F2, a ridge on
  the 42 B3 inputs pooled over the 25 pool symbols with asset-class dummies; F3, the same ridge on one symbol. B3 adds
  to HAR the session calendar of the next bar, the session state so far, semivariances, jumps, HARQ, Parkinson, the
  scheduled releases ahead and a cross-asset factor. Outputs per symbol, bar and horizon (1h, 4h, next trading day):
  the forecast `variance`, the bar's `expected` variance from the clock, `rv_star` (realised ÷ expected), `surprise`
  (realised ÷ the 1-step forecast made a bar earlier), and the `model` that produced it.
- **Vol targeting.** A book holds the weight w = min(√(σ*² / σ̂²), 3) that keeps a position's variance over the coming
  span at the target σ*², where σ̂² is the span forecast (the next trading day, or the next 7 days) of the book's
  variance: the hours' realised variance plus every jump across a closure (the weekend, the daily reopen, a dropped
  hour), each move counted once. V1 sizes once a day at the 09:00 New York bar (or once a week, at the week's first) on
  F1's span model; V2 checks every hour on F1's span model and trades only when the target leaves a 20% band around the
  weight held; V3 does the same on the pooled span ridge (B3 inputs plus asset-class dummies). Index and FX bands skip
  the checks whose next bar opens at 18:00 or 19:00 New York (the reopen).
- **Monitors.** Whether the ridge still beats F1, whether the book still delivers its target risk, and whether the
  state is fresh; a ridge that stops earning hands the symbol to F1 until a later refit's forecasts earn it back. The
  live system passes in the forecast rows and the confirmed position changes it kept; the toolkit keeps no log of its
  own.

## Inputs

- **Bars:** OHLC of 5 minutes or finer, per symbol, from any source (MT5, Binance, IB, ...). `spread` and `volume` are
  used when present and are optional; finer bars are aggregated to 5 minutes, a 5-minute bucket counting when it
  holds 5/6 of its source bars; coarser bars are refused, because an hour's realised variance needs returns inside the
  hour. The bar size is inferred from the stamps' smallest spacing; pass `bar_size` (`hourly_panel`, or per symbol to
  `hourly_panels`) when the source's is known, so a feed that lost rows systematically (every fifth 1-minute bar)
  fails the 5/6 rule instead of passing as 5-minute bars. A bar with an impossible price (non-finite or non-positive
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
  from the `holidays` package) and the release calendar (`ReleaseCalendar.from_files` on signalfoundry's
  `economic_events.parquet` and `high_impact_news.parquet`). Closures take hours out of the schedule; holidays are
  ridge inputs for symbols that keep trading. F1 needs only the closures. Closures are what is known in advance; an
  unscheduled outage is not one (the profile leaves it out unless asked), so walk-forward sees it as missing bars, as
  live does.
- **Panels the ridge reads:** a ridge forecast needs the symbol's bars and the latest bars of the factor basket (8 symbols,
  `FXPIG_BASKET`); a refit needs the 12 months before the anchor for the configured symbols, the basket and, for F2,
  the pool, and a first refit off the α cycle needs 12 months before the cycle's first anchor (see Ridge).

## Modules

| module | what it holds |
|---|---|
| `instruments.py` | instruments (25 FXPIG symbols ship; callers may pass their own) |
| `panel.py` | the hourly panel: bars of 5 minutes or finer from any source and timezone, the clock guard, the `gap` and `hole_var` of each return |
| `profile.py` | the seasonal (hour-of-week) profile |
| `calendar.py` | closures, holiday dates, releases, the coverage and fetched-month rules |
| `schedule.py` | the refit grid, the training window, which bars count as next |
| `forecasters.py` | F1 (HAR seasonal), the ridge behind F2 and F3, α tuning |
| `inputs.py` | the 42 B3 inputs and the cross-asset factor |
| `books.py` | the books V1–V3: span models, σ*², decisions, the band, cost, the weekly yardstick |
| `monitors.py` | the three monitors |
| `engine.py` | `VolConfig`, `VolEngine`: `fit`, `forecast`, `target`, `walk_forward`, `monitor`, `save`, `load` |
| `state.py` | the fitted state (`state.json` + `arrays.npz`, no pickle) |
| `clock.py` | each hour's clock fields, computed once per process |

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

Live (refit at the due grid anchor, forecast the latest closed bar from the saved state). The toolkit stores nothing
but the model: the live system keeps the rows it needs, wherever it likes, and passes them back in.

```python
config = VolConfig.default(symbols)
panels = hourly_panels(bars, instruments)                    # stamps with their true timezone
engine = VolEngine.load(config, state_dir)                   # the latest snapshot, the one before it, the pauses
if (anchor := engine.due_anchor()) is not None:              # default now: the system clock
    engine = engine.fit(panels, as_of=anchor, calendar=calendar)   # keeps the held state as the previous one
    engine.save(state_dir)                                   # also a previous state this engine fitted
forecast = engine.forecast(panels, calendar=calendar, emitted=last)   # at: now; last: the previous call's result
decision = engine.target(panels, held, calendar=calendar, last_decision=acted)
for row in decision.frame.itertuples():                      # held: {symbol: weight now}
    if row.trade and execute(row.symbol, row.next_w):        # acted: {symbol: decision bar}, kept in memory
        acted[row.symbol] = row.decision_bar
for change in confirmed_position_changes():                  # every confirmed fill, whoever traded
    kept_positions.append({"symbol": change.symbol, "w": change.weight, "effective_at": change.time})
kept_forecasts.append(forecast.frame)                        # the live system's rows, kept however it likes
report = engine.monitor(panels, calendar=calendar, forecasts=pd.concat(kept_forecasts),
                        positions=pd.DataFrame(kept_positions))   # daily is enough; the last 13 weeks are read
engine = engine.apply(report)                                # a tripped ridge monitor puts the symbol on F1
engine.save(state_dir)                                       # the pauses are saved with the model
```

The book monitor scores the positions actually held, so it takes the confirmed position changes (`symbol`, `w` the
weight held from then on, `effective_at` when it took effect), not `target`'s rows: an instruction that failed or
filled in part is not a position. `decision.frame` is the live system's to keep for its own records.

`walk_forward` returns the books as well: `wf.book` (per symbol and bar: weight held, P&L, variance, cost, |Δw|),
`wf.weekly` (per week: realised variance, q, tracking loss, P&L, cost, net, turnover, its last bar `end`) and
`wf.decisions`, every
decision or check in the shape of `target`'s rows: `decision_bar`, `target_w` (the rule's weight), `held_w` (held
before), `next_w` (to hold from the next bar), `trade`, the forecast, σ*², the span model and `issued_at`. A book's
`trade` is the instruction and `next_w` the weight to trade to.

`calendar.closures` maps a symbol to its venue's closure windows (columns `start`, `end`, timezone-aware): holidays and
early closes, which the caller knows in advance; it covers at least the next two weeks. Rebuild the two release files
(`fetch-economic-events`, `fetch-news-calendar`) at least weekly. A first live start fits the anchor before the due one
as well, because the bar that closes at an anchor is forecast by the earlier state; one `save` then writes both.

A state schema upgrade (`StateVersionError` on `load`) is a first start: before switching the live process, fit the
latest due anchor and the one before it with the new code, `save` once (it writes both), and check that
`VolEngine.load(config, state_dir).previous` is not None. `load` does not hold a previous snapshot of an older schema
(as it does not hold one fitted under another config), so a directory with only the latest anchor refitted loads, and
every bar before that anchor then fails with `StateMismatchError` until the next refit.

## Conventions

- **Bars and time.** Inside the toolkit a bar is stamped at its open in UTC and closes an hour later; every output
  time is timezone-aware UTC (`tz_convert` to any zone). `fit(as_of)` reads only bars closed by `as_of`;
  `forecast(at)` forecasts from the latest bar closed by `at` (default: the system clock). A forecast made with bar t
  has `available_at` = t + 1 h, when it could first be known, and `issued_at`, when it was issued: the call's time
  live (later than `available_at` when the feed runs late), `available_at` in walk-forward. Replay what the live
  system knew by `issued_at`; when to stop acting on a late row is the live system's call. `features()` is sorted by
  `available_at` across symbols for `pd.merge_asof(..., by="symbol")`.
- **Stale feed.** A symbol fails with `StaleDataError` when more than `max_missing_hours` (default 2) scheduled hours
  have closed since its latest bar: the feed has stopped. A weekend or a passed closure is not a missing hour.
- **Unusable inputs fail the symbol.** A panel that is missing, empty or malformed (without the columns F1, B3 or the
  books read, or an index that is not timezone-aware, sorted and unique) fails its symbol with `PanelError` in `fit`,
  `forecast`, `target` and `walk_forward`, before anything shared is prepared. A bad value fails only what reads it: a
  refit whose training window holds it, a forecast whose inputs do, the spans that sum it; a forecast that comes out
  non-finite (under a week of bars before the bar) is a failure too, not a NaN row. A missing or out-of-range clock
  value (`dst`, `ny_hour`, `weekday`, `week_open`) is a bad value like a missing `rv`: the profile reads that row as
  NaN, so it fails the F1 forecasts and the span forecasts whose rows hold it (a ridge input made from it counts as
  missing, as any missing input does) and a refit whose training window holds it, never a forecast of an earlier
  bar. The ridge's session inputs take the New York hour and the trading day from the bar stamps, not from the
  panel's columns, so their session keys stay in time order whatever a later row holds. A column in a nullable or
  object dtype (`Int64`, `Float64`, `boolean`, `pd.NA`) is read as float64 with NaN for the missing values; a panel
  in NumPy dtypes (`hourly_panel`'s) is read as it is. The schedule reaches past a long closure (up to 180 days) to
  the bars a forecast covers.
- **One symbol never stops the others.** A refit fits every symbol it can and names each other one, with the reason, in
  `state.skipped` (no panel, under 4 weeks of training bars, flat prices), and each ridge model it cannot fit in
  `state.ridge_skipped`; `fit` raises `PanelError` only when no symbol can be fitted. `forecast` and `target` return
  the symbols they could serve and map each other one to its error in `failed` (`StaleDataError`, `PanelError`, ...);
  they raise the first symbol's error only when every symbol failed.
  `walk_forward` names a symbol without a panel, with an empty one or never forecast in `forecasts.failed`.
- **Units.** `variance` is the sum of squared hourly log returns expected over the horizon (not annualised).
- **Refits.** Every 28 days at Monday 00:00 New York on the grid `anchor_origin` + 28k days (default 2025-03-03), on the 12 months before the anchor. A ridge refit needs the calendar's holidays and releases (every
  training month fetched) and the basket panels, and, for F2, the pool panels: `CalendarCoverageError` or `PoolError`
  otherwise. A pool or basket symbol with 4 weeks of training bars or fewer is left out.
- **Ridge (F2, F3).** One ridge per horizon; training origins end a trading day before the anchor. One cutoff time
  splits them for every symbol, 85% of the way from the training window's start to the anchor: the fit rows are the
  origins whose target has closed by it, the calibration rows those from it on; the calibration rows set the smear
  (per symbol) and pick α from {0.1, 1, 10, 100, 1000} by QLIKE. Everything fitted is fitted on the fit side only:
  each symbol's profile and floor for the ridge (kept in the state and used to forecast; they lag F1's by the
  calibration share), the basket profiles of the cross-asset input and the standardisation of inputs and targets. A
  symbol with under 4 weeks of bars before the cutoff, or whose smear is not finite and positive, has no ridge fit
  (F1 serves it under `Fallback.AUTO`). α is tuned at every third grid anchor (`retune_every`) and reused until the
  next. Each model takes its α from the first anchor of the cycle at which it was fitted; a run or live engine that
  starts mid-cycle refits the cycle's earlier anchors to find them, skipping (under `Fallback.AUTO`) an anchor whose
  ridge refit fails on the calendar or the pool, as walk-forward records it, so an anchor's α never depends on where
  the run started. Such a start therefore needs panels and fetched release months reaching 12 months before the
  cycle's first anchor (up to 12 months and 8 weeks before the anchor fitted), not only 12 months before it. A missing
  input counts as its fit mean. Inputs about the next bars use the trading schedule (live) or, in training and under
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
- **Release dates are as finally published.** The release files carry each event's time, not when that time became
  known. Walk-forward therefore reads every past origin's calendar inputs from the final schedule: a release that was
  rescheduled after an origin (the 2025 US shutdown delays) is seen at its final time from the start. Live reads the
  calendar as it stands at the call, so it is unaffected. Point-in-time release inputs need dated versions of the
  calendar, which the files do not have.
- **Which state.** The forecast for bar t uses the state of the latest anchor at or before t, in live and walk-forward
  alike. The engine holds the live state and the one before it: `fit` keeps the two latest anchors among those and the
  new fit (after the held state, the held state becomes the previous one; at a held anchor, the new fit replaces it;
  between the two, it replaces the previous one; before both, `ValueError`). A symbol whose bar no held state was live
  for fails with `StateMismatchError`, and one whose state is older than two refit periods (56 days on the default
  grid) at the decision time with `StaleStateError`; walk-forward never uses a state older than one period. Attaching a state fitted under another config or instrument definition raises
  `StateMismatchError` (the config digest covers the instruments).
- **Next bars.** Live and research use the instrument's trading schedule less the caller's closures
  (`NextBars.SCHEDULE`); an hour with under 50 open minutes leaves the schedule. `NextBars.PANEL` uses the next
  kept rows of the panel instead, which reads which hours the panel kept after the fact; `walk_forward` alone accepts
  it. Training targets are the
  next h kept rows in both modes: V and S are summed over the same rows, so the ratio the HAR fits is consistent.
- **Outcomes.** `walk_forward` adds `realised`, V_{t,h} over the bars the forecast covers: the next h scheduled bars,
  NaN when one of them is missing from the panel (a thin hour, or a closure the caller did not pass), or the next h
  kept rows under `NextBars.PANEL`. Live forecasts carry no outcome.
- **Surprise.** RV_t over the 1-step forecast actually issued at the previous kept bar; NaN when that forecast was for
  another bar (its `next_bar`, the first bar a forecast covers, is not t) or none was issued. Live reads it from
  `emitted` (the previous call, or the rows the live system kept, after a restart), so a closure learned afterwards cannot rewrite it;
  a symbol missing from `emitted` recomputes it from the state live for that bar. `walk_forward` also fits the anchor
  before its first window, only to issue that forecast for its first bar.
- **State files.** One folder per anchor, written to a hidden temporary folder and renamed into place, so a reader
  sees a complete snapshot or none; `load` lists again when a concurrent save removed the version it picked. Fitted
  arrays and mappings are read-only.
- **Cross-asset factor.** The mean ln RV* of the basket symbols that have a bar at that hour, and its mean over the
  last day of those hours: a closed or stale basket symbol simply drops out, identically in live and walk-forward;
  both read at least a day of each basket symbol's rows before the first origin, however long an outage before it.
  A refit reads the basket only up to the bars closed by its `as_of`.
- **Choosing forecasters.** `forecaster` is keyed by symbol (`{symbol: {horizon: kind}}`, unset horizons are F1);
  any other key raises `ValueError`. Every forecast row carries `variance_f1` (F1's forecast for the row) and
  `variance_ridge` (the configured ridge's, NaN where none could be made).

## Books

- **Config.** `VolConfig(book=...)` takes one `BookConfig` for every symbol, a mapping per symbol, or None (no
  books; the default is V1 daily). `BookConfig(kind, forecaster, cadence, band, cap, target, ...)`: `BookKind.DAILY`
  (V1) or `BookKind.BAND` (V2 with `SpanForecaster.HAR_SEASONAL`, V3 with `SpanForecaster.RIDGE_POOLED`, which needs the
  symbol in the pool). A band book is for index and metal symbols; FX and crypto showed no gain from it and need
  `allow_any_class=True`. The weekly cadence is for daily books only.
- **The book's variance.** Per bar at unit weight, rv + gap² + hole_var (from `hourly_panel`): `gap` is the move
  before the bar's realised variance starts, the jump from the previous close to a reopen (the weekend, the daily
  break, a dropped hour), 0 inside a continuous session; `hole_var` is the squared moves across the 5-minute bars
  missing inside a kept hour (a kept hour may miss two), 0 in a complete hour. Together with the 5-minute returns they
  make up the bar's whole return, so every move a held position carries is counted once, and this one variance trains
  the span models, measures σ*² and scores the weekly yardstick. The forecasters' `rv` stays the sum of the 5-minute
  returns.
- **Span forecast.** σ̂² = Σ S over the span × exp(model) × smear, where S is the seasonal profile of the book's
  variance; the span is the next trading day's bars (a day of bars) or the bars opening in the next 7 days, on the
  schedule live and on the next kept rows under `NextBars.PANEL`. F1's span model is OLS on the HAR inputs; the pooled
  span ridge reads B3 (plus the week's release count and a major-release flag for the weekly span) and the class
  dummies, with α tuned at the ridge cutoff on fit-side profiles and floors (the forecasters' split, see Ridge), then
  refitted on every training origin with the full window's. V3 falls back to F1's span model per origin like the
  forecasts do (calendar coverage, basket panels, a paused ridge, a member without a usable smear).
- **Target σ*².** Measured once, at the first refit that books the symbol: the mean span variance over the 12 months
  before it (`TargetMode.TRAILING_12M`), or a fixed annual vol over the decisions per year
  (`TargetMode.FIXED_ANNUAL`, decisions counted on the instrument's trading schedule less the closures, so a short
  history cannot inflate it). Each later refit carries it from the latest of the two states before it that holds it
  (live: the held states, whichever anchor is refitted) and measures it again only when neither does; walk-forward
  follows the same rule and sizes each window with its own state's σ*². A deployment keeps the σ*² of its first
  refit; a fresh start measures its own.
- **Training spans close by the anchor.** A training origin counts once its whole span has closed by the anchor
  (t + 7 days no later than the last hour closed by it, for the weekly span), never because the panel shows the market
  stayed shut after the anchor, and training needs no holiday calendar.
- **Decisions.** V1 decides at the 09:00 New York bar (weekdays; every day on crypto), weekly at the first of them in
  the calendar week (a run that starts midweek waits for the next week's), and holds between them. A band book checks
  every hour and trades to the target when |ln(target / held)| exceeds the band; a flat or missing position builds at
  the target. `target` answers at the latest closed bar with `trade`, `target_w` (the rule's weight), `held_w`,
  `next_w` (to hold from the next bar), `decision_bar` and `reason` (not a decision bar, the reopen, a catch-up, or why
  the span model is not the configured one).
- **A missed decision is caught up.** Pass `last_decision` (the live system's in-memory map of symbol to the
  `decision_bar` of the last V1 trade it executed): when a later decision bar passed without a trade (a failed or late
  call), the next call trades to the weight that bar's own forecast gives, exactly walk-forward's weight, only later.
  A decision bar it already holds is never traded again, so a second call in the same hour returns `trade` False.
  Without it a decision happens while its bar is the latest closed one (the 10:00-11:00 New York call), at every call
  in that hour; the instruction is a weight, not a quantity, so trading to it again moves nothing once filled.
- **Execution, cost and yardstick.** A weight set at a decision bar's close fills where the next bar's realised
  variance starts: in a continuous session at that close, after a closure at the reopen. The weight held before the
  fill earns the gap, the new weight the rest of the bar, and the variance splits the same way. Cost = |Δw| × half the
  fill bar's median spread in points ÷ its close (NaN without a `spread` column, or `BookConfig(spread=...)` in
  points); building the first position is free. The weekly yardstick, over the weeks that hold a position from their
  first bar: q = √(realised weekly variance ÷ σ*² (weekly)), the tracking loss (ln q)², P&L, cost (NaN for a week that
  traded at an unknown spread, and so its net), net and turnover.

## Monitors

`engine.monitor(panels, at, calendar, forecasts, positions)` reads the last 13 weeks of the forecast rows the live
system kept (the frames of `forecast` results) and of its confirmed position changes (`symbol`, `w`, `effective_at`),
or, without both, replays those weeks (the refits of those weeks, the book sized with the held states' σ*²). It reads
everything as it stood at `at`: the state live then (freshness, σ*², the anchor a trip records), forecast rows issued
and positions effective by then, outcomes closed by then, so a monitor replayed at a past time sees what the live
system had. A time no held state was live for raises `StateMismatchError`. A report carries its time, `apply` and
`save` keep it with the pauses, and a monitor at an earlier time raises `ValueError`: which pauses were in force
then is not known.

- **Which forecast scores.** A forecast row scores its outcome bar only when it was issued before that bar closed,
  and of several such rows the latest issued. A row's own bars are fixed at its bar, but the release calendar, the
  closures and late basket bars are read at the call, so a row issued after its outcome could carry a calendar
  revised after the fact (an unscheduled event added afterwards). A late row issued in time still counts: dropping
  those would cut the evidence exactly in feed outages, which tend to be volatile.
- **Positions.** The gap of a bar (the move from the previous close to where its realised variance starts) is carried
  by the weight held at the previous bar's close, so a change during a closure fills at the reopen. The rest of the
  bar accrues evenly over its hour (the panel holds nothing finer), so changes inside a bar split it by time: variance
  = w_gap²·gap² + mean over the hour of w² × (rv + hole_var). A change at a bar's open, the decision bar's close in a
  continuous session, holds the whole bar, exactly walk-forward's fill.

| monitor | value | flags when |
|---|---|---|
| `ridge_still_earning` | 13-week QLIKE of `variance_ridge` over `variance_f1` at 1h | above fx 1.085, index 1.018, metal 1.064, crypto 0.991 |
| `book_on_target` | median weekly q over the last 4 weeks the book held a position | outside fx 0.831-1.059, index 0.794-1.095, metal 0.857-1.115, crypto 0.859-1.045 |
| `state_freshness` | days since the last refit | over 35 (over two refit periods raises `StaleStateError`) |

The thresholds are the class's test-window 95th percentile of every 13-week ratio and the 5th-95th percentiles of the
daily book's 4-week median q, measured on this toolkit's own forecasts and books over 2025-03-03 to 2026-10-29, on
17 FXPIG symbols (11 FX, 5 indices, silver) and on BTC and ETH for crypto; the metal values rest on silver alone.

- **Enough history.** A week (7 days counted back from `at`) counts when at least 80% of its scheduled 1h outcomes
  have closed with both forecasts and a realised value (a paired score). The ridge monitor acts only with 12 of the 13
  weeks counted, the book monitor with 4 weeks that held a position from their first bar and whose panel holds at
  least 80% of their scheduled bars (a week of a few bars is a handful of squared returns: not biased, since the moves
  across missing hours are in the next bar's gap, but far too noisy for a median of four); until then the action is
  `wait` and a pause stays as it is.
- **Pause and clear.** Under `Fallback.AUTO` a tripped ridge monitor pauses the symbol's ridge (forecasts and the V3
  span go to F1, `reason` says so); the ridge is still computed while paused, so the monitor keeps scoring it. Every
  forecast row names the state that issued it (`state_anchor`), and the pause clears when the 13-week ratio is back at
  or under the threshold and the forecasts of states newer than the pause count in at least 4 weeks with a QLIKE no
  worse than F1's over them: evidence from the new model, on the window the threshold was calibrated for. The 80% is
  an initial operating threshold.
- The pauses apply to the live calls (`forecast`, `target`) only: `walk_forward` ignores them, so a research run never
  depends on a live engine's monitor. `apply` puts a report's pauses into the engine and `save` keeps them with the
  model (`monitor.json`). A book flag is a prompt to check the fills, the feed and the clock first.

## Performance

On the 25 FXPIG symbols: a refit with the default forecasters takes about 1.5 s at an α-tuning anchor (about 3 s with
V3 books on the indices and silver and gold, whose α is tuned on the fit side first; a cold start mid-cycle also
refits the cycle's first anchor). A live `forecast` with F2 at 1h and 4h takes a median of about 86-100 ms and a
live `target` (V3 on indices and metals, V1 elsewhere) about 51-68 ms, against the 100 ms the live path is held to;
these are medians of 30 warmed calls on the development machine (Windows 11, 2026-12-02), across runs at different
load, so the forecast's margin is thin there. Another runner measured 281 ms and 203 ms; measure on the deployment
host before relying on the gate. A 16-month walk-forward with V3 books takes about a
minute. Each hour's clock fields are computed once per process (`clock.py`), and a live decision reads only the rows
it needs.

## Tests

`ml/tests/volatility/`, on seeded synthetic data, CI included: causality, live equals walk-forward, the time and state
contracts, the calendar rules and the fallback, the books' decisions, live `target` equal to walk-forward (daily,
weekly and band books), the catch-up and no second trade on an executed decision, the book accounting across a reopen
and across a missing bar inside an hour on known prices, the ridge's one cutoff and fit-side preprocessing on
staggered histories, the monitors with a pause and its clear on a newer state's evidence, which forecast row scores
an outcome, a monitor at a past time, the book monitor on confirmed positions split by time and on covered weeks only,
bad clock values (NaN and pandas NA) scoped to what reads them and never changing an earlier forecast, a declared bar
size, a schema upgrade's state folder, the hour clock and the causal span rule, and three regression
snapshots: `snapshots/f1_synthetic.json` (17 KB, F1's walk-forward in both next-bar modes
with closures), `snapshots/ridge_synthetic.json` (8 KB, F2 and F3 across two α retunes and three reuses) and
`snapshots/books_synthetic.json` (V3 and weekly V1 on the schedule with closures). After an intended change to the
numbers, regenerate them with
`OKMICH_VOL_REGENERATE=1 pytest ml/tests/volatility/test_regression_snapshot*.py` and review the JSON diff.
