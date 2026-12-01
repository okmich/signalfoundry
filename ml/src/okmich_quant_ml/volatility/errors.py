"""Errors raised by the volatility toolkit. Every error subclasses ``VolError``.

Data and clock errors always raise. With ``Fallback.AUTO``, calendar and pool errors at forecast time turn into an F1
forecast instead (the result says so).
"""
from __future__ import annotations


class VolError(Exception):
    """Base class of every volatility-toolkit error."""


class ClockError(VolError):
    """Bars that are not UTC, not sorted and unique, or not on the hour."""


class PanelError(VolError):
    """Too few bars for a fit or a feature, or a panel without the columns a step needs."""


class CalendarCoverageError(VolError):
    """The release calendar does not reach far enough past the forecast time."""


class PoolError(VolError):
    """Basket symbols missing at a forecast, or pool symbols missing at a refit."""


class StaleDataError(VolError):
    """The latest closed bar is older than the trading schedule allows: the feed has stopped."""


class StaleStateError(VolError):
    """The state a forecast would use is older than the hard limit (56 days)."""


class StateMismatchError(VolError):
    """A state that does not belong to the request: fitted under another config or instrument definition, or anchored
    after the bar to forecast (no state the engine holds was live for that bar)."""


class StateVersionError(VolError):
    """A saved state written by an incompatible schema version."""
