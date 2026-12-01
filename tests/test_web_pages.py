"""The web pages and the dermatologist login."""
from fastapi.testclient import TestClient

from src.serving import app as serving
from src.serving import auth


def client():
    return TestClient(serving.app, follow_redirects=False)


def test_patient_page_is_served():
    r = client().get("/submit")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/html")
    assert "/cases" in r.text and "Send" in r.text


def test_login_page_is_served():
    r = client().get("/login")
    assert r.status_code == 200 and "/login" in r.text


def test_review_page_sends_visitors_to_login():
    r = client().get("/review")
    assert r.status_code == 303 and r.headers["location"] == "/login"


def test_review_page_is_served_to_a_logged_in_doctor():
    c = client()
    c.cookies.set(auth.COOKIE, auth.new_session())
    r = c.get("/review")
    assert r.status_code == 200
    assert "/queue" in r.text and "/decision" in r.text


def test_login_then_logout(monkeypatch):
    monkeypatch.setenv("DOCTOR_USER", "doc")
    monkeypatch.setenv("DOCTOR_PASSWORD", "pw")
    c = client()
    assert c.post("/login", data={"username": "doc", "password": "wrong"}).status_code == 401
    assert c.get("/queue").status_code == 401
    assert c.post("/login", data={"username": "doc", "password": "pw"}).status_code == 200
    assert c.get("/queue").status_code == 200
    assert c.post("/logout").status_code == 200
    assert c.get("/queue").status_code == 401
