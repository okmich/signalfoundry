"""The scheduled-release calendar the ridge forecasters read: a reader, the event names and the coverage rule.

The toolkit never fetches. signalfoundry's ``okmich_quant_pipeline.news_calendar`` builds two files,
``economic_events.parquet`` (ForexFactory, one month per request) and ``high_impact_news.parquet`` (the agencies'
calendars); the toolkit reads their union of (timestamp_utc, event_name), deduplicated. ``ml`` cannot import
``pipeline``, so the event names are kept here; a test in ``pipeline/tests`` checks they are a subset of
``news_calendar.EventName``.
"""
from __future__ import annotations

import enum
from collections.abc import Iterable
from pathlib import Path

import pandas as pd

from okmich_quant_ml.volatility.errors import CalendarCoverageError

NY = "America/New_York"


class ReleaseEvent(enum.StrEnum):
    US_NFP = "US_NFP"
    US_CPI = "US_CPI"
    US_PPI = "US_PPI"
    US_PCE = "US_PCE"
    US_RETAIL_SALES = "US_RETAIL_SALES"
    US_GDP = "US_GDP"
    US_FOMC_STATEMENT = "US_FOMC_STATEMENT"
    US_FOMC_PRESS_CONFERENCE = "US_FOMC_PRESS_CONFERENCE"
    EU_ECB_RATE_DECISION = "EU_ECB_RATE_DECISION"
    EU_ECB_PRESS_CONFERENCE = "EU_ECB_PRESS_CONFERENCE"
    UK_BOE_RATE_DECISION = "UK_BOE_RATE_DECISION"


MAJOR_EVENTS: tuple[ReleaseEvent, ...] = (ReleaseEvent.US_NFP, ReleaseEvent.US_CPI, ReleaseEvent.US_FOMC_STATEMENT)
MONTHLY_EVENTS: tuple[ReleaseEvent, ...] = (ReleaseEvent.US_NFP, ReleaseEvent.US_CPI, ReleaseEvent.US_PPI,
                                            ReleaseEvent.US_PCE, ReleaseEvent.US_RETAIL_SALES)
CALENDAR_COLUMNS = ("timestamp_utc", "event_name")


def load_calendar(source: pd.DataFrame | Path | str | Iterable[Path | str]) -> pd.DataFrame:
    """(timestamp_utc, event_name) of the known release events, sorted, deduplicated, in UTC nanoseconds.

    ``source`` is a frame, one parquet path, or several paths whose rows are unioned (signalfoundry's two files)."""
    if isinstance(source, pd.DataFrame):
        frames = [source]
    elif isinstance(source, (str, Path)):
        frames = [pd.read_parquet(source)]
    else:
        frames = [pd.read_parquet(p) for p in source]
    events = pd.concat([f.loc[:, list(CALENDAR_COLUMNS)] for f in frames], ignore_index=True)
    events["timestamp_utc"] = pd.to_datetime(events["timestamp_utc"], utc=True).dt.as_unit("ns")
    events = events[events["event_name"].isin(list(ReleaseEvent))]
    return events.drop_duplicates().sort_values("timestamp_utc").reset_index(drop=True)


def coverage_end(calendar: pd.DataFrame) -> pd.Timestamp:
    """The end (UTC) of the last New York calendar month that holds all five monthly releases. A list of instants cannot
    show coverage by itself; a month with the full monthly set is taken as fetched."""
    ny = pd.DatetimeIndex(calendar["timestamp_utc"]).tz_convert(NY)
    month = ny.tz_localize(None).to_period("M")
    names = calendar["event_name"].to_numpy()
    full = [m for m, g in pd.Series(names, index=month).groupby(level=0)
            if set(MONTHLY_EVENTS) <= set(g.to_numpy())]
    if not full:
        raise CalendarCoverageError("the calendar holds no month with all five monthly releases")
    return (max(full) + 1).to_timestamp().tz_localize(NY).tz_convert("UTC")


def check_coverage(end: pd.Timestamp, needed_until: pd.Timestamp) -> None:
    if needed_until >= end:
        raise CalendarCoverageError(f"the calendar covers until {end}, a forecast needs {needed_until}")
