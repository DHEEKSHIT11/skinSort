"""GET /metrics serves the queue numbers in Prometheus text format."""
from fastapi import HTTPException

from tests.test_queue_api import PHOTO, make_client


def test_metrics_endpoint_reports_the_queue():
    client = make_client(HTTPException(503, "no model"), HTTPException(503, "no model"))
    first = client.post("/cases", files=PHOTO).json()["case_id"]
    client.post("/cases", files=PHOTO)
    client.post(f"/cases/{first}/decision", json={"final_tier": "urgent"})
    r = client.get("/metrics")
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/plain")
    lines = r.text.splitlines()
    assert "skinsort_cases_received_total 2" in lines
    assert 'skinsort_cases_scored_total{scorer="fallback"} 2' in lines
    assert 'skinsort_queue_open_cases{tier="priority"} 1' in lines
    assert "skinsort_decisions_total 1" in lines
    assert "skinsort_override_rate 1.0" in lines   # fallback said priority, the doctor said urgent


def test_metrics_is_valid_when_nothing_has_happened():
    r = make_client().get("/metrics")
    assert r.status_code == 200
    assert "skinsort_cases_received_total 0" in r.text.splitlines()
    assert "skinsort_override_rate" not in r.text   # no decisions yet, so no rate to report
