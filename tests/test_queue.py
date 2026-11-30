"""Unit tests for src/queue/ranker.py."""
from datetime import datetime, timedelta, timezone

import pytest

from src.queue.ranker import Case, QueueConfig, days_waiting, rank, score

NOW = datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc)
CFG = QueueConfig(base={"routine": 0, "priority": 50, "urgent": 100}, urgent_weight=30, aging_per_day=2.0)


def case(case_id, tier, p=0.1, waited_days=0.0):
    return Case(case_id, tier, p, NOW - timedelta(days=waited_days))


def order(cases):
    return [c.case_id for c in rank(cases, CFG, NOW)]


def test_tier_decides_the_main_order():
    assert order([case("r", "routine"), case("u", "urgent"), case("p", "priority")]) == ["u", "p", "r"]


def test_higher_p_urgent_goes_first_inside_a_tier():
    assert order([case("low", "priority", 0.1), case("high", "priority", 0.6)]) == ["high", "low"]


def test_waiting_lifts_an_old_routine_case_above_a_new_priority_case():
    cases = [case("new_priority", "priority", 0.2), case("old_routine", "routine", 0.05, 40)]
    assert order(cases) == ["old_routine", "new_priority"]


def test_waiting_does_not_let_a_routine_case_pass_a_fresh_urgent_case():
    cases = [case("old_routine", "routine", 0.05, 40), case("new_urgent", "urgent", 0.3)]
    assert order(cases) == ["new_urgent", "old_routine"]


def test_ties_are_broken_by_case_id_so_the_order_is_stable():
    assert order([case("b", "priority", 0.2), case("a", "priority", 0.2)]) == ["a", "b"]


def test_timestamp_without_timezone_is_treated_as_utc():
    naive = Case("x", "routine", 0.1, datetime(2026, 11, 30, 12, 0))
    assert days_waiting(naive, NOW) == pytest.approx(1.0)


def test_cases_from_the_future_do_not_get_negative_aging():
    future = Case("f", "routine", 0.0, NOW + timedelta(days=1))
    assert days_waiting(future, NOW) == 0.0
    assert score(future, CFG, NOW) == 0.0


def test_bad_tier_or_probability_is_rejected():
    with pytest.raises(ValueError, match="tier"):
        Case("x", "critical", 0.1, NOW)
    with pytest.raises(ValueError, match="p_urgent"):
        Case("x", "urgent", 1.5, NOW)


def test_real_config_file_loads():
    cfg = QueueConfig.load()
    assert set(cfg.base) == {"routine", "priority", "urgent"}
    assert cfg.base["urgent"] > cfg.base["priority"] > cfg.base["routine"]


def test_config_missing_a_tier_is_rejected(tmp_path):
    bad = tmp_path / "queue.yaml"
    bad.write_text("base: {urgent: 1, priority: 1}\nurgent_weight: 1\naging_per_day: 1\n")
    with pytest.raises(ValueError, match="routine"):
        QueueConfig.load(bad)
