"""Unit tests for src/queue/store.py."""
from datetime import datetime, timedelta, timezone

import pytest

from src.queue.ranker import Case
from src.queue.store import CaseStore

NOW = datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc)


def case(case_id, tier="priority", p=0.2, minutes_ago=0):
    return Case(case_id, tier, p, NOW - timedelta(minutes=minutes_ago))


def test_open_cases_come_back_oldest_first():
    store = CaseStore()
    store.add_case(case("new", minutes_ago=1))
    store.add_case(case("old", minutes_ago=60))
    assert [c.case_id for c in store.open_cases()] == ["old", "new"]


def test_a_stored_case_keeps_its_values():
    store = CaseStore()
    store.add_case(case("a", "urgent", 0.4, 5))
    [stored] = store.open_cases()
    assert (stored.tier, stored.p_urgent, stored.submitted_at) == ("urgent", 0.4, NOW - timedelta(minutes=5))


def test_duplicate_case_id_is_rejected():
    store = CaseStore()
    store.add_case(case("a"))
    with pytest.raises(ValueError, match="already exists"):
        store.add_case(case("a"))


def test_decision_closes_the_case_and_records_agreement():
    store = CaseStore()
    store.add_case(case("a", "urgent"))
    store.add_case(case("b", "routine"))
    assert store.decide("a", "urgent", NOW)["agreed"] is True
    assert store.decide("b", "priority", NOW)["agreed"] is False
    assert store.open_cases() == []


def test_unknown_closed_or_invalid_decisions_are_rejected():
    store = CaseStore()
    store.add_case(case("a"))
    with pytest.raises(KeyError):
        store.decide("missing", "urgent")
    with pytest.raises(ValueError, match="final_tier"):
        store.decide("a", "critical")
    store.decide("a", "priority", NOW)
    with pytest.raises(ValueError, match="already closed"):
        store.decide("a", "urgent")


def test_override_rate_is_none_until_a_decision_exists_then_counts_changes():
    store = CaseStore()
    assert store.override_rate() is None
    for name, tier in (("a", "urgent"), ("b", "routine"), ("c", "priority"), ("d", "priority")):
        store.add_case(case(name, tier))
    store.decide("a", "urgent", NOW)      # agreed
    store.decide("b", "priority", NOW)    # changed
    store.decide("c", "priority", NOW)    # agreed
    store.decide("d", "urgent", NOW)      # changed
    assert store.override_rate() == 0.5


def test_data_survives_reopening_a_database_file(tmp_path):
    path = str(tmp_path / "queue.db")
    CaseStore(path).add_case(case("a"))
    assert [c.case_id for c in CaseStore(path).open_cases()] == ["a"]


def test_timestamp_without_timezone_is_stored_as_utc():
    store = CaseStore()
    store.add_case(Case("a", "routine", 0.1, datetime(2026, 12, 1, 12, 0)))
    assert store.open_cases()[0].submitted_at == NOW


def test_details_and_photo_file_are_stored_and_returned():
    store = CaseStore()
    store.add_case(case("a", "urgent", 0.4), details={"q_itch": "yes", "sex": "female", "age": "60"}, photo_file="a.jpg")
    stored = store.get_case("a")
    assert stored["details"] == {"q_itch": "yes", "sex": "female", "age": "60"}
    assert stored["photo_file"] == "a.jpg" and stored["tier"] == "urgent" and stored["status"] == "open"


def test_get_case_returns_none_for_unknown_id_and_shows_closed_status():
    store = CaseStore()
    assert store.get_case("missing") is None
    store.add_case(case("a"))
    store.decide("a", "priority", NOW)
    assert store.get_case("a")["status"] == "closed"
    assert store.get_case("a")["details"] == {}
