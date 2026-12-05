"""Doctor's views of the queue (src/queue/views.py and GET /queue?sort=&age=)."""
from datetime import datetime, timedelta, timezone

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.queue.ranker import Case
from src.queue.store import CaseStore
from src.queue.views import age_group, answer_rank, arrange
from src.serving.auth import require_doctor
from src.serving.queue_routes import add_queue_routes

NOW = datetime.now(timezone.utc)


def record(case_id, tier="priority", p=0.1, hours_ago=0, **details):
    return {"case_id": case_id, "tier": tier, "p_urgent": p, "details": details,
            "submitted_at": (NOW - timedelta(hours=hours_ago)).isoformat()}


def ids(records):
    return [r["case_id"] for r in records]


def test_age_groups_follow_the_pipeline_bins():
    assert [age_group({"age": a}) for a in ("12", "29.9", "30", "44", "45", "60", "74", "75", "101")] == \
        ["0-29", "0-29", "30-44", "30-44", "45-59", "60-74", "60-74", "75+", "75+"]
    assert age_group({}) == age_group({"age": ""}) == age_group({"age": "abc"}) == "unknown"


def test_pain_and_itch_rank_numbers_then_yes_then_none_then_unanswered():
    values = ["0", "", "yes", "3", "no", "10", None]
    assert sorted(values, key=answer_rank) == ["10", "3", "yes", "0", "no", "", None]


def test_arrange_sorts_and_filters_but_keeps_ties_in_recommended_order():
    ranked = [record("a", "urgent", 0.30, 1, q_hurt="2", age="70"),
              record("b", "urgent", 0.60, 5, q_hurt="9", age="40"),
              record("c", "routine", 0.02, 9, q_hurt="yes"),
              record("d", "priority", 0.10, 3, q_hurt="9", age="33")]
    assert ids(arrange(ranked)) == ["a", "b", "c", "d"]                      # recommended: unchanged
    assert ids(arrange(ranked, "severity")) == ["b", "a", "d", "c"]
    assert ids(arrange(ranked, "oldest")) == ["c", "b", "d", "a"]
    assert ids(arrange(ranked, "pain")) == ["b", "d", "a", "c"]             # b, d tie at 9: queue order kept
    assert ids(arrange(ranked, "recommended", "30-44")) == ["b", "d"]
    assert ids(arrange(ranked, "pain", "unknown")) == ["c"]
    with pytest.raises(ValueError):
        arrange(ranked, "newest")


def client_with(cases):
    app = FastAPI()
    app.state.queue_store = store = CaseStore()
    app.dependency_overrides[require_doctor] = lambda: "doc-1"

    async def unused(**kwargs):
        raise AssertionError("not called")

    add_queue_routes(app, unused)
    for case_id, tier, p, hours_ago, details in cases:
        store.add_case(Case(case_id, tier, p, NOW - timedelta(hours=hours_ago)), "model", details, f"{case_id}.jpg")
    return TestClient(app)


def test_queue_endpoint_sorts_filters_and_keeps_queue_positions():
    c = client_with([("old-routine", "routine", 0.02, 30, {"q_hurt": "8", "age": "81"}),
                     ("new-urgent", "urgent", 0.50, 1, {"q_hurt": "1", "age": "52"}),
                     ("mid-priority", "priority", 0.20, 10, {"age": "52"})])
    default = c.get("/queue").json()
    assert [x["case_id"] for x in default["cases"]] == ["new-urgent", "mid-priority", "old-routine"]
    assert [x["position"] for x in default["cases"]] == [1, 2, 3]
    assert default["cases"][0]["details"] == {"q_hurt": "1", "age": "52"} and default["cases"][0]["scored_by"] == "model"
    oldest = c.get("/queue?sort=oldest").json()["cases"]
    assert [(x["case_id"], x["position"]) for x in oldest] == [("old-routine", 3), ("mid-priority", 2), ("new-urgent", 1)]
    assert [x["case_id"] for x in c.get("/queue?sort=pain").json()["cases"]] == ["old-routine", "new-urgent", "mid-priority"]
    filtered = c.get("/queue?age=45-59").json()
    assert filtered["open_cases"] == 3 and [x["case_id"] for x in filtered["cases"]] == ["new-urgent", "mid-priority"]
    assert c.get("/queue?sort=newest").status_code == 422 and c.get("/queue?age=20-30").status_code == 422
