"""Volatility toolkit: forecasting (expected variance from the clock and the market's own level) and vol targeting.

PROMOTED from the lab's volatility forecast horse race (signalfoundry-lab ``research/vol_forecast_horse_race``); the
promotion spec is ``ideation/vol_forecast_horse_race_promotion.md`` in the lab. Build in progress: this stage holds the
forecasters (F1 HAR seasonal, F2 pooled ridge on B3, F3 own-symbol ridge on B3), the vol-targeting books (V1 daily,
V2 F1 band, V3 pooled-ridge band) and the monitors.

    from okmich_quant_ml.volatility import VolConfig, VolEngine, hourly_panels, FXPIG_INSTRUMENTS
    panels = hourly_panels(bars, FXPIG_INSTRUMENTS)                     # bars stamped with their true timezone
    engine = VolEngine(VolConfig(symbols=("EURUSD", "US500")))
    wf = engine.walk_forward(panels, start=pd.Timestamp("2025-03-03", tz="America/New_York"))
    features = wf.forecasts.features()                                  # join as-of on available_at
"""
from okmich_quant_ml.volatility.books import BookConfig, BookKind, Cadence, SpanForecaster, TargetMode
from okmich_quant_ml.volatility.calendar import (MAJOR_EVENTS, MONTHLY_EVENTS, HolidayCentre, HolidayDates,
                                                 MarketCalendar, ReleaseCalendar, ReleaseEvent, check_coverage,
                                                 coverage_end, load_calendar)
from okmich_quant_ml.volatility.engine import (BookDecision, Fallback, ForecasterKind, VolConfig, VolEngine,
                                              VolForecast, WalkForward)
from okmich_quant_ml.volatility.errors import (CalendarCoverageError, ClockError, PanelError, PoolError,
                                               StaleDataError, StaleStateError, StateMismatchError, StateVersionError,
                                               VolError)
from okmich_quant_ml.volatility.forecasters import Horizon, RidgeModel, SymbolFit, fit_symbol
from okmich_quant_ml.volatility.inputs import B3_COLUMNS, CLASS_COLUMNS
from okmich_quant_ml.volatility.instruments import (FXPIG_BASKET, FXPIG_INSTRUMENTS, FXPIG_POOL, AssetClass,
                                                    Instrument, instrument)
from okmich_quant_ml.volatility.monitors import Action, ForecastLog, Monitor, MonitorReport
from okmich_quant_ml.volatility.panel import hourly_panel, hourly_panels
from okmich_quant_ml.volatility.profile import SeasonalProfile
from okmich_quant_ml.volatility.schedule import NextBars, anchors, due_anchor, schedule_grid
from okmich_quant_ml.volatility.state import VolState, saved_states

__all__ = [
    "Action", "anchors", "AssetClass", "B3_COLUMNS", "BookConfig", "BookDecision", "BookKind", "Cadence",
    "CalendarCoverageError", "check_coverage", "CLASS_COLUMNS", "ClockError", "coverage_end", "due_anchor",
    "Fallback", "fit_symbol", "ForecasterKind", "ForecastLog", "FXPIG_BASKET", "FXPIG_INSTRUMENTS", "FXPIG_POOL",
    "HolidayCentre", "HolidayDates", "Horizon", "hourly_panel", "hourly_panels", "Instrument", "instrument",
    "load_calendar", "MAJOR_EVENTS", "MarketCalendar", "Monitor", "MonitorReport", "MONTHLY_EVENTS", "NextBars",
    "PanelError", "PoolError", "ReleaseCalendar", "ReleaseEvent", "RidgeModel", "saved_states", "schedule_grid",
    "SeasonalProfile", "SpanForecaster", "StaleDataError", "StaleStateError", "StateMismatchError",
    "StateVersionError", "SymbolFit", "TargetMode", "VolConfig", "VolEngine", "VolError", "VolForecast", "VolState",
    "WalkForward",
]
