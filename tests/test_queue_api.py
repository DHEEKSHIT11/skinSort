"""API tests for the review-queue endpoints (src/serving/queue_routes.py)."""
import time
import io

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from PIL import Image

from src.queue.store import CaseStore
from src.serving import app as serving
from src.serving.auth import COOKIE, new_session, require_doctor
from src.serving.identity import User, require_user
from src.serving.queue_routes import add_queue_routes

URGENT = {"triage": "urgent", "probabilities": {"routine": 0.5, "priority": 0.1, "urgent": 0.4}}
ROUTINE = {"triage": "routine", "probabilities": {"routine": 0.9, "priority": 0.05, "urgent": 0.05}}


def photo_bytes():
    buf = io.BytesIO()
    Image.fromarray(np.full((50, 50, 3), 120, dtype=np.uint8)).save(buf, format="JPEG")
    return buf.getvalue()


PHOTO = {"photo": ("a.jpg", photo_bytes(), "image/jpeg")}
PATIENT = User("pat-test", "patient", "patient@example.com")      # sending a case needs an account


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
    app.dependency_overrides[require_doctor] = lambda: None   # these tests are not about login
    app.dependency_overrides[require_user] = lambda: PATIENT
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
    time.sleep(0.05)  # distinct timestamps: the Windows clock can tick coarsely
    second = client.post("/cases", files=PHOTO).json()["case_id"]
    cases = client.get("/queue").json()["cases"]
    assert [c["case_id"] for c in cases] == [first, second]
    assert all(c["tier"] == "priority" and c["p_urgent"] == 0.0 for c in cases)


def test_real_api_falls_back_when_no_model_is_loaded(tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_DIR", str(tmp_path / "no_model_here"))
    serving._state.clear()
    monkeypatch.setattr(serving.app.state, "queue_store", CaseStore(), raising=False)
    monkeypatch.setitem(serving.app.dependency_overrides, require_user, lambda: PATIENT)
    client = TestClient(serving.app)
    client.cookies.set(COOKIE, new_session())   # the doctor is logged in
    assert client.post("/cases", files=PHOTO).status_code == 201
    [case] = client.get("/queue").json()["cases"]
    assert case["tier"] == "priority" and case["p_urgent"] == 0.0


def test_doctor_can_open_a_case_with_its_answers_and_photo(tmp_path):
    client = make_client(URGENT)
    answers = {"q_itch": "yes", "q_changed": "no", "q_bleed": "", "sex": "female", "age": "62"}
    case_id = client.post("/cases", files=PHOTO, data=answers).json()["case_id"]
    opened = client.get(f"/cases/{case_id}").json()
    assert opened["details"] == {"q_itch": "yes", "q_changed": "no", "sex": "female", "age": "62"}
    assert opened["tier"] == "urgent" and opened["p_urgent"] == 0.4 and opened["status"] == "open"
    assert opened["photo_url"] == f"/cases/{case_id}/photo"
    photo = client.get(opened["photo_url"])
    assert photo.status_code == 200 and photo.content == PHOTO["photo"][1]
    assert (tmp_path / "queue_photos" / f"{case_id}.jpg").is_file()


def test_unknown_case_has_no_page_or_photo():
    client = make_client()
    assert client.get("/cases/nope").status_code == 404
    assert client.get("/cases/nope/photo").status_code == 404


def test_files_that_are_not_jpeg_or_png_are_rejected_and_not_saved(tmp_path):
    client = make_client()
    junk = {"photo": ("a.jpg", b"this is not an image", "image/jpeg")}
    assert client.post("/cases", files=junk).status_code == 400
    gif = io.BytesIO()
    Image.new("RGB", (10, 10)).save(gif, format="GIF")
    assert client.post("/cases", files={"photo": ("a.gif", gif.getvalue(), "image/gif")}).status_code == 415
    assert client.get("/queue").json()["open_cases"] == 0
    assert not (tmp_path / "queue_photos").exists()


def test_a_photo_over_the_size_limit_is_rejected(monkeypatch):
    monkeypatch.setattr("src.serving.queue_routes.MAX_PHOTO_BYTES", 100)
    assert make_client().post("/cases", files=PHOTO).status_code == 413


def test_png_is_accepted_and_saved_with_a_png_name(tmp_path):
    png = io.BytesIO()
    Image.new("RGB", (20, 20), "white").save(png, format="PNG")
    client = make_client(ROUTINE)
    case_id = client.post("/cases", files={"photo": ("x.png", png.getvalue(), "image/png")}).json()["case_id"]
    assert (tmp_path / "queue_photos" / f"{case_id}.png").is_file()


def test_a_case_rejected_by_the_scorer_saves_no_photo(tmp_path):
    client = make_client(HTTPException(422, "answer must be yes/no"))
    assert client.post("/cases", files=PHOTO, data={"q_itch": "maybe"}).status_code == 422
    assert not (tmp_path / "queue_photos").exists()


def test_the_uploaded_filename_is_never_used(tmp_path):
    client = make_client(ROUTINE)
    evil = {"photo": ("../../evil.jpg", PHOTO["photo"][1], "image/jpeg")}
    case_id = client.post("/cases", files=evil).json()["case_id"]
    assert [p.name for p in (tmp_path / "queue_photos").iterdir()] == [f"{case_id}.jpg"]


def test_queue_stats_summarise_the_queue_for_the_review_page():
    client = make_client(URGENT, ROUTINE, HTTPException(503, "no model"))
    urgent_id = client.post("/cases", files=PHOTO).json()["case_id"]
    client.post("/cases", files=PHOTO)
    client.post("/cases", files=PHOTO)                      # saved by the fallback
    assert client.get("/queue/stats").json()["override_rate"] is None
    client.post(f"/cases/{urgent_id}/decision", json={"final_tier": "priority"})
    stats = client.get("/queue/stats").json()
    assert stats["received"] == 3 and stats["decisions"] == 1
    assert stats["scored_by"] == {"model": 2, "fallback": 1}
    assert stats["open_by_tier"] == {"routine": 1, "priority": 1, "urgent": 0}
    assert stats["override_rate"] == 1.0 and stats["oldest_open_days"] >= 0


def test_queue_stats_need_a_dermatologist_session():
    client = TestClient(serving.app)
    assert client.get("/queue/stats").status_code == 401
