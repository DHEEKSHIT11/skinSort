"""The web pages are served by the app."""
from fastapi.testclient import TestClient

from src.serving import app as serving


def test_patient_page_is_served():
    r = TestClient(serving.app).get("/submit")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/html")
    assert "/cases" in r.text and "Send" in r.text


def test_review_page_is_served():
    r = TestClient(serving.app).get("/review")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/html")
    assert "/queue" in r.text and "/decision" in r.text
