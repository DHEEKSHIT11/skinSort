"""/health must answer 200 even when no model is available."""
from fastapi.testclient import TestClient

from src.serving import app as serving


def test_health_without_model(tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_DIR", str(tmp_path / "nothing_here"))
    serving._state.clear()
    r = TestClient(serving.app).get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "model_loaded": False, "model": {}}
