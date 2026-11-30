"""Shared test settings: queue files go to a temporary folder, never into the repo."""
import pytest


@pytest.fixture(autouse=True)
def queue_files(tmp_path, monkeypatch):
    monkeypatch.setenv("QUEUE_PHOTOS", str(tmp_path / "queue_photos"))
    monkeypatch.setenv("QUEUE_DB", str(tmp_path / "queue.db"))
