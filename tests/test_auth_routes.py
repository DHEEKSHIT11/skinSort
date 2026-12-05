"""The patient-data routes need a dermatologist session; patients and monitors do not."""
import json
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from src.queue.store import CaseStore
from src.serving import auth
from src.serving.queue_routes import add_queue_routes
from tests.test_queue_api import PHOTO


async def no_model(**kwargs):
    raise HTTPException(503, "no model")


def real_client():
    app = FastAPI()
    app.state.queue_store = CaseStore()
    add_queue_routes(app, no_model)
    return TestClient(app)


def test_doctor_routes_refuse_visitors():
    client = real_client()
    assert client.get("/queue").status_code == 401
    assert client.get("/cases/abc").status_code == 401
    assert client.get("/cases/abc/photo").status_code == 401
    assert client.post("/cases/abc/decision", json={"final_tier": "urgent"}).status_code == 401


def test_doctor_routes_work_with_a_session():
    client = real_client()
    client.cookies.set(auth.COOKIE, auth.new_session())
    assert client.get("/queue").status_code == 200


def test_the_session_cookie_survives_firebase_hosting():
    # skinsortapp.web.app forwards to Cloud Run and strips every cookie except "__session"
    hosting = json.loads((Path(__file__).parents[1] / "firebase.json").read_text())["hosting"]
    assert auth.COOKIE == "__session"
    assert hosting["site"] == "skinsortapp"
    assert hosting["rewrites"] == [{"source": "**", "run": {"serviceId": "skinsort", "region": "us-central1"}}]


def test_sending_a_case_needs_an_account_but_monitoring_does_not():
    client = real_client()
    assert client.post("/cases", files=PHOTO).status_code == 401
    assert client.app.state.queue_store.open_cases() == []
    assert client.get("/metrics").status_code == 200
