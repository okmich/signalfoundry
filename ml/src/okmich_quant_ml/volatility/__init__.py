"""Volatility toolkit: forecasting (expected variance from the clock and the market's own level) and vol targeting.

PROMOTED from the lab's volatility forecast horse race (signalfoundry-lab ``research/vol_forecast_horse_race``); the
promotion spec is ``ideation/vol_forecast_horse_race_promotion.md`` in the lab. Build in progress: this stage holds the
foundations and F1 (HAR seasonal).

    from okmich_quant_ml.volatility import VolConfig, VolEngine, hourly_panels, FXPIG_INSTRUMENTS
    panels = hourly_panels(bars, FXPIG_INSTRUMENTS, utc_offset=2)      # broker bars (naive, UTC+2) → hourly bars
    engine = VolEngine(VolConfig(symbols=("EURUSD", "US500")))
    wf = engine.walk_forward(panels, start=pd.Timestamp("2025-03-03", tz="America/New_York"))
    features = wf.forecasts.features()                                  # join as-of on available_at
"""
from okmich_quant_ml.volatility.calendar import (MAJOR_EVENTS, MONTHLY_EVENTS, ReleaseEvent, check_coverage,
                                                 coverage_end, load_calendar)
from okmich_quant_ml.volatility.engine import ForecasterKind, VolConfig, VolEngine, VolForecast, WalkForward
from okmich_quant_ml.volatility.errors import (CalendarCoverageError, ClockError, PanelError, PoolError,
                                               StaleDataError, StaleStateError, StateMismatchError, StateVersionError,
                                               VolError)
from okmich_quant_ml.volatility.forecasters import Horizon, SymbolFit, fit_symbol
from okmich_quant_ml.volatility.instruments import (FXPIG_BASKET, FXPIG_INSTRUMENTS, FXPIG_POOL, AssetClass,
                                                    Instrument, instrument)
from okmich_quant_ml.volatility.panel import hourly_panel, hourly_panels
from okmich_quant_ml.volatility.profile import SeasonalProfile
from okmich_quant_ml.volatility.schedule import NextBars, anchors, due_anchor, schedule_grid
from okmich_quant_ml.volatility.state import VolState, saved_states

__all__ = [
    "AssetClass", "CalendarCoverageError", "ClockError", "FXPIG_BASKET", "FXPIG_INSTRUMENTS", "FXPIG_POOL",
    "ForecasterKind", "Horizon", "Instrument", "MAJOR_EVENTS", "MONTHLY_EVENTS", "NextBars", "PanelError", "PoolError",
    "ReleaseEvent", "SeasonalProfile", "StaleDataError", "StaleStateError", "StateMismatchError", "StateVersionError", "SymbolFit",
    "VolConfig", "VolEngine", "VolError", "VolForecast", "VolState", "WalkForward", "anchors", "check_coverage",
    "coverage_end", "due_anchor", "fit_symbol", "hourly_panel", "hourly_panels", "instrument", "load_calendar",
    "saved_states", "schedule_grid",
]
