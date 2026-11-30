"""API tests for the review-queue endpoints (src/serving/queue_routes.py)."""
import io

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from PIL import Image

from src.queue.store import CaseStore
from src.serving import app as serving
from src.serving.queue_routes import add_queue_routes

URGENT = {"triage": "urgent", "probabilities": {"routine": 0.5, "priority": 0.1, "urgent": 0.4}}
ROUTINE = {"triage": "routine", "probabilities": {"routine": 0.9, "priority": 0.05, "urgent": 0.05}}


def photo_bytes():
    buf = io.BytesIO()
    Image.fromarray(np.full((50, 50, 3), 120, dtype=np.uint8)).save(buf, format="JPEG")
    return buf.getvalue()


PHOTO = {"photo": ("a.jpg", photo_bytes(), "image/jpeg")}


def make_client(*results):
    """An app with only the queue routes. Each call to the fake scorer returns (or raises) the next result."""
    pending = list(results)

    async def fake_score(**kwargs):
        result = pending.pop(0)
        if isinstance(result, Exception):
            raise result
        return result

    app = FastAPI()
    app.state.queue_store = CaseStore()
    add_queue_routes(app, fake_score)
    return TestClient(app)


def test_patient_gets_no_score_tier_or_position():
    r = make_client(URGENT).post("/cases", files=PHOTO)
    assert r.status_code == 201
    assert set(r.json()) == {"case_id", "status"} and r.json()["status"] == "received"


def test_queue_lists_the_most_urgent_case_first():
    client = make_client(ROUTINE, URGENT)
    routine_id = client.post("/cases", files=PHOTO).json()["case_id"]
    urgent_id = client.post("/cases", files=PHOTO).json()["case_id"]
    queue = client.get("/queue").json()
    assert queue["open_cases"] == 2
    assert [c["case_id"] for c in queue["cases"]] == [urgent_id, routine_id]
    assert [c["position"] for c in queue["cases"]] == [1, 2]
    assert queue["cases"][0]["tier"] == "urgent" and queue["cases"][0]["p_urgent"] == 0.4


def test_empty_queue():
    assert make_client().get("/queue").json() == {"open_cases": 0, "cases": []}


def test_decision_removes_the_case_from_the_queue():
    client = make_client(URGENT)
    case_id = client.post("/cases", files=PHOTO).json()["case_id"]
    r = client.post(f"/cases/{case_id}/decision", json={"final_tier": "priority"})
    assert r.status_code == 200
    assert r.json() == {"case_id": case_id, "model_tier": "urgent", "final_tier": "priority", "agreed": False}
    assert client.get("/queue").json()["open_cases"] == 0


def test_decision_errors():
    client = make_client(URGENT)
    case_id = client.post("/cases", files=PHOTO).json()["case_id"]
    assert client.post("/cases/nope/decision", json={"final_tier": "urgent"}).status_code == 404
    assert client.post(f"/cases/{case_id}/decision", json={"final_tier": "critical"}).status_code == 422
    assert client.post(f"/cases/{case_id}/decision", json={"final_tier": "urgent"}).status_code == 200
    assert client.post(f"/cases/{case_id}/decision", json={"final_tier": "urgent"}).status_code == 409


def test_a_bad_photo_is_rejected_and_nothing_is_saved():
    client = make_client(HTTPException(400, "could not score the photo"))
    assert client.post("/cases", files=PHOTO).status_code == 400
    assert client.get("/queue").json()["open_cases"] == 0


def test_model_down_still_saves_cases_first_come_first_served():
    client = make_client(HTTPException(503, "no model"), HTTPException(503, "no model"))
    first = client.post("/cases", files=PHOTO).json()["case_id"]
    second = client.post("/cases", files=PHOTO).json()["case_id"]
    cases = client.get("/queue").json()["cases"]
    assert [c["case_id"] for c in cases] == [first, second]
    assert all(c["tier"] == "priority" and c["p_urgent"] == 0.0 for c in cases)


def test_real_api_falls_back_when_no_model_is_loaded(tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_DIR", str(tmp_path / "no_model_here"))
    serving._state.clear()
    monkeypatch.setattr(serving.app.state, "queue_store", CaseStore(), raising=False)
    client = TestClient(serving.app)
    assert client.post("/cases", files=PHOTO).status_code == 201
    [case] = client.get("/queue").json()["cases"]
    assert case["tier"] == "priority" and case["p_urgent"] == 0.0
