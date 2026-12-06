"""Both case stores behave the same: SQLite (local, tests) and Firestore (cloud).

The Firestore half runs only against the Firestore emulator, never a real project:

    firebase emulators:exec --only firestore --project demo-skinsort \
        ".venv-model/bin/pytest -q tests/test_store_contract.py"

Without the emulator (e.g. in CI) those cases are skipped and SQLite is still checked.
"""
import os
import sqlite3
import uuid
from datetime import datetime, timedelta, timezone

import pytest

from src.queue.ranker import Case
from src.queue.store import CaseStore

NOW = datetime(2026, 12, 1, 9, 0, tzinfo=timezone.utc)


def sqlite_store():
    return CaseStore()


def firestore_store():
    if not os.environ.get("FIRESTORE_EMULATOR_HOST"):
        pytest.skip("Firestore emulator not running (see the module docstring)")
    from google.cloud import firestore

    from src.queue.firestore_store import FirestoreCaseStore
    client = firestore.Client(project=os.environ.get("GCLOUD_PROJECT", "demo-skinsort"))
    return FirestoreCaseStore(client=client, prefix=f"t{uuid.uuid4().hex[:8]}_")   # fresh collections per test


@pytest.fixture(params=[sqlite_store, firestore_store], ids=["sqlite", "firestore"])
def store(request):
    return request.param()


def add(store, case_id, tier="priority", p=0.1, minutes=0, patient=None, scored_by="model", details=None,
        stats=None):
    store.add_case(Case(case_id, tier, p, NOW + timedelta(minutes=minutes)), scored_by, details or {},
                   f"{case_id}.jpg", patient_id=patient, photo_stats=stats)


def test_a_case_round_trips(store):
    add(store, "c1", "urgent", 0.42, patient="pat-1", details={"q_itch": "7", "sex": "female"})
    found = store.get_case("c1")
    assert found == {"case_id": "c1", "tier": "urgent", "p_urgent": 0.42, "submitted_at": NOW.isoformat(),
                     "scored_by": "model", "status": "open", "details": {"q_itch": "7", "sex": "female"},
                     "photo_file": "c1.jpg", "patient_id": "pat-1", "decided_at": None, "photo_stats": {},
                     "consent_training": False}
    assert store.get_case("nope") is None
    with pytest.raises(ValueError):
        add(store, "c1")


def test_photo_stats_are_kept_for_drift_monitoring(store):
    stats = {"brightness": 141.2, "contrast": 24.5, "sharpness": 80.1, "width": 1200.0, "height": 900.0}
    add(store, "c1", stats=stats)
    assert store.get_case("c1")["photo_stats"] == stats
    assert store.open_case_records()[0]["photo_stats"] == stats


def test_training_consent_is_stored_and_can_change(store):
    store.add_case(Case("c1", "routine", 0.1, NOW), "model", {}, "c1.jpg", consent_training=True)
    add(store, "c2")
    assert store.get_case("c1")["consent_training"] is True and store.get_case("c2")["consent_training"] is False
    assert store.set_training_consent("c1", False) is True and store.get_case("c1")["consent_training"] is False
    assert store.set_training_consent("nope", True) is False


def test_case_records_since_includes_closed_cases_oldest_first(store):
    add(store, "old", minutes=-60 * 24 * 40)            # 40 days before NOW: outside a 30-day window
    add(store, "late", minutes=10)
    add(store, "early", minutes=5)
    store.decide("early", "urgent", now=NOW + timedelta(hours=1))
    found = store.case_records_since(NOW - timedelta(days=30))
    assert [c["case_id"] for c in found] == ["early", "late"]
    assert found[0]["status"] == "closed" and found[0]["decided_at"] is not None


def test_open_cases_come_oldest_first(store):
    add(store, "late", minutes=5)
    add(store, "early", minutes=1)
    assert [c.case_id for c in store.open_cases()] == ["early", "late"]
    assert store.open_cases()[0].submitted_at == NOW + timedelta(minutes=1)
    records = store.open_case_records()
    assert [r["case_id"] for r in records] == ["early", "late"] and records[0]["details"] == {}
    store.decide("early", "priority")
    assert [r["case_id"] for r in store.open_case_records()] == ["late"]


def test_deciding_closes_the_case_and_records_who(store):
    add(store, "c1", "urgent", patient="pat-1")
    add(store, "c2", "routine")
    assert store.decide("c1", "priority", now=NOW + timedelta(hours=1), doctor_id="doc-1") == {
        "case_id": "c1", "model_tier": "urgent", "final_tier": "priority", "agreed": False}
    store.decide("c2", "routine", now=NOW + timedelta(hours=2))
    assert [c.case_id for c in store.open_cases()] == []
    assert store.get_case("c1")["status"] == "closed"
    assert store.get_case("c1")["decided_at"] == (NOW + timedelta(hours=1)).isoformat()
    assert [(d["case_id"], d["doctor_id"], d["agreed"]) for d in store.decisions()] == [
        ("c1", "doc-1", False), ("c2", None, True)]
    assert store.override_rate() == 0.5
    with pytest.raises(ValueError, match="closed"):
        store.decide("c1", "urgent")
    with pytest.raises(KeyError):
        store.decide("nope", "urgent")
    with pytest.raises(ValueError):
        add(store, "c3")
        store.decide("c3", "critical")


def test_stats(store):
    assert store.stats(NOW)["override_rate"] is None
    add(store, "a", "urgent")
    add(store, "b", "routine", scored_by="fallback")
    add(store, "c", "urgent")
    store.decide("c", "urgent")
    stats = store.stats(NOW + timedelta(days=2))
    assert stats["received"] == 3 and stats["scored_by"] == {"model": 2, "fallback": 1}
    assert stats["open_by_tier"] == {"routine": 1, "priority": 0, "urgent": 1}
    assert stats["decisions"] == 1 and stats["override_rate"] == 0.0
    assert stats["oldest_open_days"] == pytest.approx(2.0)


def test_a_patient_sees_their_cases_newest_first(store):
    add(store, "old", patient="pat-1", minutes=1)
    add(store, "new", patient="pat-1", minutes=9)
    add(store, "someone-else", patient="pat-2")
    add(store, "anonymous")
    assert [c["case_id"] for c in store.cases_for_patient("pat-1")] == ["new", "old"]
    assert store.cases_for_patient("nobody") == []


def test_accounts(store):
    user, created = store.upsert_user("pat-1", "patient", "p@example.com", "Asha", now=NOW)
    assert created and user == {"uid": "pat-1", "role": "patient", "email": "p@example.com", "name": "Asha",
                                "created_at": NOW.isoformat()}
    user, created = store.upsert_user("pat-1", "doctor", None, None)
    assert not created and user["role"] == "doctor" and user["name"] == "Asha" and user["email"] == "p@example.com"
    assert store.get_user("nobody") is None


def test_phones(store):
    store.add_device("token-a", "pat-1", "ios", now=NOW)
    store.add_device("token-b", "pat-1", "android", now=NOW + timedelta(minutes=1))
    assert store.device_tokens("pat-1") == ["token-a", "token-b"]
    assert store.remove_device("token-a", "pat-2") is False                 # not theirs
    assert store.remove_device("token-a", "pat-1") is True
    store.add_device("token-b", "pat-2", "android")                         # phone changed hands
    assert store.device_tokens("pat-1") == [] and store.device_tokens("pat-2") == ["token-b"]
    assert store.remove_device("token-b") is True and store.remove_device("token-b") is False


def test_an_old_sqlite_file_gets_the_new_columns(tmp_path):
    path = tmp_path / "old.db"
    db = sqlite3.connect(path)
    db.executescript("""
        CREATE TABLE cases (case_id TEXT PRIMARY KEY, tier TEXT NOT NULL, p_urgent REAL NOT NULL,
            submitted_at TEXT NOT NULL, scored_by TEXT NOT NULL DEFAULT 'model', status TEXT NOT NULL DEFAULT 'open',
            details TEXT NOT NULL DEFAULT '{}', photo_file TEXT);
        CREATE TABLE decisions (id INTEGER PRIMARY KEY AUTOINCREMENT, case_id TEXT NOT NULL, model_tier TEXT NOT NULL,
            final_tier TEXT NOT NULL, agreed INTEGER NOT NULL, decided_at TEXT NOT NULL);
        INSERT INTO cases (case_id, tier, p_urgent, submitted_at) VALUES ('kept', 'urgent', 0.3, '2026-11-30T10:00:00+00:00');
    """)
    db.commit()
    db.close()
    store = CaseStore(str(path))
    assert store.get_case("kept")["patient_id"] is None
    store.decide("kept", "urgent", doctor_id="doc-1")
    assert store.decisions()[0]["doctor_id"] == "doc-1"
