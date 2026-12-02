"""The volatility toolkit keeps its own release-event names (``ml`` cannot import ``pipeline``); they must stay a subset
of the names this calendar writes, or the toolkit would silently read no events of a kind."""
from okmich_quant_ml.volatility import MAJOR_EVENTS, MONTHLY_EVENTS, ReleaseEvent
from okmich_quant_pipeline.news_calendar import EventName


def test_release_events_are_calendar_event_names():
    names = {e.value for e in EventName}
    assert {e.value for e in ReleaseEvent} <= names
    assert set(MAJOR_EVENTS) <= set(ReleaseEvent) and set(MONTHLY_EVENTS) <= set(ReleaseEvent)
