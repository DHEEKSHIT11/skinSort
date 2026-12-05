"""The deploy smoke test (src/serving/smoke.py) passes on the real app and catches broken deploys.

The real app runs here with a stand-in model, so a smoke failure in the CD pipeline means the
deployed server is broken, not that the smoke test and the app disagree.
"""
import pandas as pd
import pytest
from fastapi.testclient import TestClient

import src.serving.app as serving
from src.queue.store import CaseStore
from src.serving import auth, smoke


class StandInModel:
    def predict(self, rows):
        return pd.DataFrame([{"triage": "priority", "urgent": False, "p_urgent": 0.05,
                              "p_priority": 0.55, "p_routine": 0.40, "tau": 0.075}] * len(rows))


@pytest.fixture
def live(monkeypatch):
    """The whole app, set up like the cloud: Firebase sign-in on, no shared doctor login."""
    monkeypatch.setenv("FIREBASE_PROJECT_ID", "skinsort-test")
    monkeypatch.setenv("FIREBASE_API_KEY", "AIza-public-key")
    monkeypatch.delenv("DOCTOR_USER", raising=False)
    monkeypatch.delenv("DOCTOR_PASSWORD", raising=False)
    monkeypatch.setattr(auth, "_failures", {})
    monkeypatch.setattr(serving.app.state, "queue_store", CaseStore(), raising=False)
    monkeypatch.setitem(serving._state, "model", StandInModel())
    monkeypatch.setitem(serving._state, "info", {"model": "stand-in"})
    client = TestClient(serving.app, follow_redirects=False)

    def fetch(method, path, body=None, headers=None):
        r = client.request(method, path, content=body, headers=headers or {})
        return r.status_code, {k.lower(): v for k, v in r.headers.items()}, r.content
    return fetch


def test_a_healthy_server_passes(live):
    assert smoke.run(live, wait_seconds=0) == []


def broken(fetch, request, reply):
    def changed(method, path, body=None, headers=None):
        return reply if (method, path) == request else fetch(method, path, body, headers)
    return changed


@pytest.mark.parametrize("request_,reply,caught", [
    (("GET", "/health"), (200, {}, b'{"model_loaded": false}'), "/health"),
    (("POST", "/cases"), (201, {}, b'{"case_id": "x"}'), "without an account"),
    (("POST", "/login"), (303, {"set-cookie": "__session=x"}, b""), "demo doctor login"),
    (("POST", "/triage"), (503, {}, b'{"detail": "no model"}'), "the model scores"),
    (("GET", "/submit"), (500, {}, b""), "GET /submit"),
    (("GET", "/auth-config.js"), (200, {}, b"window.SKINSORT_AUTH = {\"firebase\": null};"), "sign-in"),
], ids=["model-missing", "anonymous-cases", "demo-login-on", "model-crashes", "page-broken", "sign-in-off"])
def test_a_broken_server_fails(live, request_, reply, caught):
    failed = smoke.run(broken(live, request_, reply), wait_seconds=0)
    assert failed and caught in failed[0]


def test_it_waits_for_a_slow_start_then_gives_up(live, monkeypatch):
    calls = []

    def starting(method, path, body=None, headers=None):
        calls.append(path)
        raise ConnectionError("not listening yet")
    monkeypatch.setattr(smoke.time, "sleep", lambda s: None)
    failed = smoke.run(starting, wait_seconds=0.05, pause=0.01)
    assert failed == ["/health: not listening yet"] and len(calls) >= 1


def test_the_sample_photo_is_a_real_jpeg():
    assert smoke.sample_photo()[:3] == b"\xff\xd8\xff"
