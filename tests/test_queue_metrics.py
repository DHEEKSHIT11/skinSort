"""The numbers behind /metrics."""
from datetime import datetime, timedelta, timezone

from src.queue.ranker import Case
from src.queue.store import CaseStore

NOW = datetime(2026, 1, 10, 12, tzinfo=timezone.utc)


def test_stats_empty_store():
    s = CaseStore().stats(NOW)
    assert s["received"] == 0 and s["scored_by"] == {}
    assert s["open_by_tier"] == {"routine": 0, "priority": 0, "urgent": 0}
    assert s["oldest_open_days"] == 0.0 and s["override_rate"] is None


def test_stats_counts_open_cases_and_oldest_wait():
    store = CaseStore()
    store.add_case(Case("a", "urgent", 0.9, NOW - timedelta(days=3)))
    store.add_case(Case("b", "priority", 0.0, NOW - timedelta(days=1)), scored_by="fallback")
    store.add_case(Case("c", "routine", 0.1, NOW - timedelta(days=10)))
    store.decide("c", "priority", now=NOW)
    s = store.stats(NOW)
    assert s["received"] == 3
    assert s["scored_by"] == {"model": 2, "fallback": 1}
    assert s["open_by_tier"] == {"routine": 0, "priority": 1, "urgent": 1}
    assert s["oldest_open_days"] == 3.0   # case c is closed, so it no longer counts
    assert s["decisions"] == 1 and s["override_rate"] == 1.0
