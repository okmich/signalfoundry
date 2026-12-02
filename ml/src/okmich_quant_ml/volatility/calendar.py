"""What is known in advance, from the caller: venue closures, the holiday dates of three centres and the release
calendar, passed together as one ``MarketCalendar``.

They stay separate inside because they do opposite things. A closure takes hours out of a symbol's trading schedule:
no forecast, no score, no missing-hour count. A holiday flag is a ridge input (B3) for symbols that keep trading: FX
trades through NYSE, English and Japanese holidays, thinner. Releases feed the B3 event counts.

The toolkit never fetches. signalfoundry's ``okmich_quant_pipeline.news_calendar`` builds two files,
``economic_events.parquet`` (ForexFactory, one month per request) and ``high_impact_news.parquet`` (the agencies'
calendars); ``ReleaseCalendar.from_files`` reads their union of (timestamp_utc, event_name), deduplicated. ``ml`` cannot
import ``pipeline``, so the event names are kept here; a test in ``pipeline/tests`` checks they are a subset of
``news_calendar.EventName``.

Coverage (spec §2.4): before a ridge forecast, the calendar must reach past the next trading day (``coverage_end``, the
end of the last New York month holding all five monthly releases) and every New York month the inputs read must have
been fetched. A month is fetched when the ForexFactory file holds a row in it: that source is fetched a month per
request and every month since 2011 holds rows, while the five monthly releases alone go missing in genuine months (PCE
outside its month, the October-December 2025 US shutdown).
"""
from __future__ import annotations

import datetime as dt
import enum
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType

import numpy as np
import pandas as pd

from okmich_quant_ml.volatility.clock import HOUR_CLOCK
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


class HolidayCentre(enum.StrEnum):
    """The centres whose holidays are B3 inputs; the order is the order of the ``holiday_*`` columns."""

    NYSE = "nyse"
    UK = "uk"                        # England
    JAPAN = "japan"


MAJOR_EVENTS: tuple[ReleaseEvent, ...] = (ReleaseEvent.US_NFP, ReleaseEvent.US_CPI, ReleaseEvent.US_FOMC_STATEMENT)
MONTHLY_EVENTS: tuple[ReleaseEvent, ...] = (ReleaseEvent.US_NFP, ReleaseEvent.US_CPI, ReleaseEvent.US_PPI,
                                            ReleaseEvent.US_PCE, ReleaseEvent.US_RETAIL_SALES)
CALENDAR_COLUMNS = ("timestamp_utc", "event_name")


def _frames(source: pd.DataFrame | Path | str | Iterable[pd.DataFrame | Path | str]) -> list[pd.DataFrame]:
    if isinstance(source, (pd.DataFrame, str, Path)):
        source = [source]
    return [s if isinstance(s, pd.DataFrame) else pd.read_parquet(s) for s in source]


def load_calendar(source: pd.DataFrame | Path | str | Iterable[pd.DataFrame | Path | str]) -> pd.DataFrame:
    """(timestamp_utc, event_name) of the known release events, sorted, deduplicated, in UTC nanoseconds.

    ``source`` is a frame, one parquet path, or several frames or paths whose rows are unioned (signalfoundry's two
    files)."""
    events = pd.concat([f.loc[:, list(CALENDAR_COLUMNS)] for f in _frames(source)], ignore_index=True)
    events["timestamp_utc"] = pd.to_datetime(events["timestamp_utc"], utc=True).dt.as_unit("ns")
    events = events[events["event_name"].isin(list(ReleaseEvent))]
    return events.drop_duplicates().sort_values("timestamp_utc").reset_index(drop=True)


def _ny_months(stamps) -> pd.PeriodIndex:
    return pd.DatetimeIndex(pd.to_datetime(stamps, utc=True)).tz_convert(NY).tz_localize(None).to_period("M")


def coverage_end(calendar: pd.DataFrame) -> pd.Timestamp:
    """The end (UTC) of the last New York calendar month that holds all five monthly releases."""
    month = _ny_months(calendar["timestamp_utc"])
    names = calendar["event_name"].to_numpy()
    full = [m for m, g in pd.Series(names, index=month).groupby(level=0)
            if set(MONTHLY_EVENTS) <= set(g.to_numpy())]
    if not full:
        raise CalendarCoverageError("the calendar holds no month with all five monthly releases")
    return (max(full) + 1).to_timestamp().tz_localize(NY).tz_convert("UTC")


def check_coverage(end: pd.Timestamp, needed_until: pd.Timestamp) -> None:
    if needed_until >= end:
        raise CalendarCoverageError(f"the calendar covers until {end}, a forecast needs {needed_until}")


@dataclass(frozen=True, eq=False)
class ReleaseCalendar:
    """The release events and the New York months their month-by-month source was fetched for."""

    events: pd.DataFrame                                      # load_calendar's frame
    fetched_months: frozenset[pd.Period]

    def __post_init__(self) -> None:
        events = load_calendar(self.events)
        object.__setattr__(self, "events", events)
        object.__setattr__(self, "fetched_months", frozenset(pd.Period(m, freq="M") for m in self.fetched_months))
        object.__setattr__(self, "_stamps", pd.DatetimeIndex(events["timestamp_utc"]).as_unit("ns").asi8)
        major = events["event_name"].isin(list(MAJOR_EVENTS)).to_numpy()
        object.__setattr__(self, "_major", pd.DatetimeIndex(events["timestamp_utc"][major]).as_unit("ns").asi8)
        object.__setattr__(self, "_end", coverage_end(events))

    @classmethod
    def from_files(cls, economic_events: pd.DataFrame | Path | str,
                   high_impact_news: pd.DataFrame | Path | str) -> "ReleaseCalendar":
        """signalfoundry's two calendar files: the union of their events; fetched months from the ForexFactory file
        (``economic_events``), which is fetched a month per request."""
        ff, agency = _frames(economic_events)[0], _frames(high_impact_news)[0]
        return cls(load_calendar([ff, agency]), frozenset(_ny_months(ff["timestamp_utc"]).unique()))

    @property
    def stamps(self) -> np.ndarray:
        """Every event instant, UTC nanoseconds, sorted."""
        return self._stamps

    @property
    def major_stamps(self) -> np.ndarray:
        """The instants of the major releases (NFP, CPI, FOMC statement), UTC nanoseconds, sorted."""
        return self._major

    @property
    def coverage_end(self) -> pd.Timestamp:
        return self._end

    def covers(self, starts: np.ndarray, until: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Per pair of UTC-nanosecond instants: whether ``check(start, until)`` passes, and why where it does not."""
        ok = until < self._end.value
        why = np.full(len(starts), "", dtype=object)
        why[~ok] = [f"the calendar covers until {self._end}, the inputs need {pd.Timestamp(int(u), tz='UTC')}"
                    for u in until[~ok]]
        if len(starts):
            m0, m1 = HOUR_CLOCK.fields(starts).ny_month, HOUR_CLOCK.fields(until).ny_month
            fetched = np.array(sorted(m.ordinal for m in self.fetched_months), dtype=np.int64)
            for d in range(int((m1 - m0).max()) + 1):
                month = m0 + d
                gap = (month <= m1) & ~np.isin(month, fetched)
                why[gap & ok] = [f"the release calendar was not fetched for {pd.Period(ordinal=int(m), freq='M')}"
                                 for m in month[gap & ok]]
                ok &= ~gap
        return ok, why

    def check(self, start: pd.Timestamp, until: pd.Timestamp) -> None:
        """``CalendarCoverageError`` unless the calendar reaches past ``until`` and every New York month in
        [start, until] was fetched."""
        check_coverage(self._end, until)
        months = pd.period_range(_ny_months([start])[0], _ny_months([until])[0], freq="M")
        missing = [str(m) for m in months if m not in self.fetched_months]
        if missing:
            raise CalendarCoverageError(f"the release calendar was not fetched for {missing}")


@dataclass(frozen=True)
class HolidayDates:
    """The holiday dates of each ``HolidayCentre`` over [first_year, last_year]."""

    dates: Mapping[HolidayCentre, frozenset[dt.date]]
    first_year: int
    last_year: int
    _day_numbers: Mapping[HolidayCentre, np.ndarray] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        missing = [c for c in HolidayCentre if c not in self.dates]
        if missing:
            raise ValueError(f"holiday dates lack {missing}")
        object.__setattr__(self, "dates", MappingProxyType({HolidayCentre(c): frozenset(d)
                                                            for c, d in self.dates.items()}))
        object.__setattr__(self, "_day_numbers", MappingProxyType({
            c: np.sort(np.array(sorted(d), dtype="datetime64[D]").astype(np.int64)) for c, d in self.dates.items()}))

    @classmethod
    def standard(cls, first_year: int = 2010, last_year: int = 2040) -> "HolidayDates":
        """The study's calendars from ``holidays``: NYSE (financial), England (GB, ENG) and Japan."""
        import holidays
        years = range(first_year, last_year + 1)
        return cls({HolidayCentre.NYSE: frozenset(holidays.financial_holidays("NYSE", years=years).keys()),
                    HolidayCentre.UK: frozenset(holidays.country_holidays("GB", subdiv="ENG", years=years).keys()),
                    HolidayCentre.JAPAN: frozenset(holidays.country_holidays("JP", years=years).keys())},
                   first_year, last_year)

    def check(self, start: pd.Timestamp, until: pd.Timestamp) -> None:
        """``CalendarCoverageError`` unless the dates cover the years of [start, until]."""
        if start.year < self.first_year or until.year > self.last_year:
            raise CalendarCoverageError(f"holiday dates cover {self.first_year}-{self.last_year}, the inputs need "
                                        f"{start.year}-{until.year}")

    def flags(self, days: np.ndarray) -> np.ndarray:
        """(n, 3) 1.0 where the trading-day date is a holiday of each centre (``HolidayCentre`` order), NaN where the
        date is NaT. Raises ``CalendarCoverageError`` for a date outside the covered years."""
        days = np.asarray(days)
        if not np.issubdtype(days.dtype, np.datetime64):
            days = pd.DatetimeIndex(days).to_numpy(dtype="datetime64[ns]")
        days = days.astype("datetime64[D]")
        ok = ~np.isnat(days)
        years = days[ok].astype("datetime64[Y]").astype(np.int64) + 1970
        if len(years) and (years.min() < self.first_year or years.max() > self.last_year):
            raise CalendarCoverageError(f"holiday dates cover {self.first_year}-{self.last_year}, the inputs need "
                                        f"{years.min()}-{years.max()}")
        out = np.full((len(days), len(HolidayCentre)), np.nan)
        numbers = days[ok].astype(np.int64)
        for j, c in enumerate(HolidayCentre):
            known = self._day_numbers[c]
            pos = np.minimum(np.searchsorted(known, numbers), max(len(known) - 1, 0))
            out[ok, j] = (known[pos] == numbers).astype(float) if len(known) else 0.0
        return out


@dataclass(frozen=True, eq=False)
class MarketCalendar:
    """Everything known in advance, from the caller: per-symbol closure windows (columns ``start``, ``end``,
    timezone-aware, [start, end)), the centres' holiday dates and the release calendar. F1 needs only the closures;
    the ridge forecasters need the holidays and the releases too."""

    closures: Mapping[str, pd.DataFrame] = field(default_factory=dict)
    holidays: HolidayDates | None = None
    releases: ReleaseCalendar | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "closures", MappingProxyType(dict(self.closures)))

    def for_ridge(self) -> tuple[HolidayDates, ReleaseCalendar]:
        """The holidays and releases a ridge forecaster reads; ``CalendarCoverageError`` when either is missing."""
        if self.holidays is None or self.releases is None:
            raise CalendarCoverageError("the ridge forecasters need the calendar's holiday dates and release calendar")
        return self.holidays, self.releases


NO_CALENDAR = MarketCalendar()
