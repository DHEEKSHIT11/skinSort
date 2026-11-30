"""Unit tests for src/queue/simulate.py (the clinic simulation)."""
from collections import Counter
from datetime import timedelta

import pytest

from src.queue.ranker import QueueConfig
from src.queue.simulate import MODEL_GIVEN_TRUE, P_URGENT_RANGE, START, SimCase, make_arrivals, run_clinic, summarise

CFG = QueueConfig(base={"routine": 0, "priority": 50, "urgent": 100}, urgent_weight=30, aging_per_day=2.0)


def sim_case(case_id, model_tier="priority", arrived_day=0.5, p=0.05, true_tier=None):
    return SimCase(case_id, true_tier or model_tier, model_tier, p, START + timedelta(days=arrived_day))


def waits_by_id(results):
    return {r["case_id"]: r["wait_days"] for r in results}


def test_arrivals_are_repeatable_sorted_and_inside_the_period():
    first = make_arrivals(days=20, per_day=10, seed=7)
    assert first == make_arrivals(days=20, per_day=10, seed=7)
    assert first != make_arrivals(days=20, per_day=10, seed=8)
    times = [c.arrived_at for c in first]
    assert times == sorted(times)
    assert START <= times[0] and times[-1] < START + timedelta(days=20)
    assert len({c.case_id for c in first}) == len(first)


def test_p_urgent_stays_inside_the_range_of_the_tier_the_model_chose():
    for c in make_arrivals(days=30, per_day=10):
        low, high = P_URGENT_RANGE[c.model_tier]
        assert low <= c.p_urgent <= high


def test_true_mix_can_be_changed():
    cases = make_arrivals(days=10, per_day=10, true_mix={"routine": 0, "priority": 0, "urgent": 1})
    assert cases and {c.true_tier for c in cases} == {"urgent"}


def test_model_mistakes_follow_the_real_test_results():
    urgent = [c for c in make_arrivals(days=300, per_day=50) if c.true_tier == "urgent"]
    share_flagged = sum(c.model_tier == "urgent" for c in urgent) / len(urgent)
    expected = MODEL_GIVEN_TRUE["urgent"][2] / sum(MODEL_GIVEN_TRUE["urgent"])
    assert share_flagged == pytest.approx(expected, abs=0.05)


def test_first_come_first_served_reviews_oldest_first():
    cases = [sim_case("a", arrived_day=0.1), sim_case("b", "urgent", 0.2), sim_case("c", "routine", 0.3)]
    done = run_clinic(cases, "fifo", capacity=1, config=CFG)
    assert [r["case_id"] for r in done] == ["a", "b", "c"]
    assert waits_by_id(done)["a"] == pytest.approx(0.9)


def test_queue_reviews_the_urgent_looking_case_first():
    cases = [sim_case("old_routine", "routine", 0.1, 0.01), sim_case("new_urgent", "urgent", 0.2, 0.4)]
    done = run_clinic(cases, "queue", capacity=1, config=CFG)
    assert [r["case_id"] for r in done] == ["new_urgent", "old_routine"]


def test_the_doctor_never_reviews_more_than_capacity_a_day():
    cases = [sim_case(f"c{i}", arrived_day=0.5) for i in range(10)]
    for policy in ("fifo", "queue"):
        done = run_clinic(cases, policy, capacity=3, config=CFG)
        assert len(done) == 10
        assert Counter(round(r["wait_days"], 6) for r in done) == {0.5: 3, 1.5: 3, 2.5: 3, 3.5: 1}


def test_nobody_is_reviewed_before_arriving():
    done = run_clinic([sim_case("late", arrived_day=5.5)], "queue", capacity=1, config=CFG)
    assert done[0]["wait_days"] == pytest.approx(0.5)


def test_unknown_policy_is_rejected():
    with pytest.raises(ValueError, match="policy"):
        run_clinic([], "random", capacity=1, config=CFG)


def routine_wait(aging):
    """One routine case, then one new priority case every day, with a doctor who reviews one case a day."""
    stream = [sim_case(f"p{i}", "priority", i + 0.2) for i in range(5)]
    cases = [sim_case("routine", "routine", 0.05, 0.01)] + stream
    config = QueueConfig(base={"routine": 0, "priority": 50, "urgent": 100}, urgent_weight=30, aging_per_day=aging)
    return waits_by_id(run_clinic(cases, "queue", capacity=1, config=config))["routine"]


def test_strong_aging_stops_a_routine_case_waiting_behind_a_stream_of_priority_cases():
    assert routine_wait(aging=0) > 5
    assert routine_wait(aging=100) < 2.5


def test_summarise_gives_waits_by_true_tier():
    results = [{"true_tier": "urgent", "wait_days": w} for w in (1, 2, 3, 4, 100)]
    stats = summarise(results, cap_days=30)
    urgent = stats["urgent"]
    assert urgent["cases"] == 5 and urgent["mean"] == pytest.approx(22.0) and urgent["median"] == 3
    assert urgent["max"] == 100 and urgent["over_cap"] == pytest.approx(0.2)
    assert urgent["p95"] == pytest.approx(80.8)
    assert stats["routine"] is None and stats["priority"] is None
