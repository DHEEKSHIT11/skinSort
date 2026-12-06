"""SQLite storage for the review queue, the patients' accounts and their phones.

Used for tests and local runs. In the cloud the same methods are backed by Firestore
(src/queue/firestore_store.py), so the API code does not care which one it gets.
"""
import json
import sqlite3
import threading
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from src.queue.ranker import TIERS, Case, days_waiting

SCHEMA = """
CREATE TABLE IF NOT EXISTS cases (
    case_id      TEXT PRIMARY KEY,
    tier         TEXT NOT NULL,
    p_urgent     REAL NOT NULL,
    submitted_at TEXT NOT NULL,
    scored_by    TEXT NOT NULL DEFAULT 'model',
    status       TEXT NOT NULL DEFAULT 'open',
    details      TEXT NOT NULL DEFAULT '{}',
    photo_file   TEXT,
    patient_id   TEXT,
    photo_stats  TEXT,
    consent_training INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS decisions (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    case_id    TEXT NOT NULL REFERENCES cases(case_id),
    model_tier TEXT NOT NULL,
    final_tier TEXT NOT NULL,
    agreed     INTEGER NOT NULL,
    decided_at TEXT NOT NULL,
    doctor_id  TEXT
);
CREATE TABLE IF NOT EXISTS users (
    uid        TEXT PRIMARY KEY,
    role       TEXT NOT NULL,
    email      TEXT,
    name       TEXT,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS devices (
    token      TEXT PRIMARY KEY,
    uid        TEXT NOT NULL,
    platform   TEXT,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS cases_by_patient ON cases (patient_id);
CREATE INDEX IF NOT EXISTS devices_by_user ON devices (uid);
"""
# columns added after the first release: a queue.db from before gets them on open
ADDED_COLUMNS = [("cases", "patient_id", "TEXT"), ("decisions", "doctor_id", "TEXT"), ("cases", "photo_stats", "TEXT"),
                 ("cases", "consent_training", "INTEGER NOT NULL DEFAULT 0")]


def _iso(value: datetime) -> str:
    """UTC ISO text; a timestamp without a timezone is treated as UTC."""
    value = value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value.astimezone(timezone.utc)
    return value.isoformat()


def _now(now: Optional[datetime]) -> datetime:
    return now or datetime.now(timezone.utc)


class CaseStore:
    """Use CaseStore("queue.db") to keep data between restarts; the default ":memory:" forgets everything."""

    def __init__(self, path: str = ":memory:"):
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._lock = threading.Lock()   # the API serves requests from several threads
        with self._lock, self._db:
            for table, column, kind in ADDED_COLUMNS:      # before SCHEMA: its indexes need the columns
                have = {r["name"] for r in self._db.execute(f"PRAGMA table_info({table})")}
                if have and column not in have:
                    self._db.execute(f"ALTER TABLE {table} ADD COLUMN {column} {kind}")
            self._db.executescript(SCHEMA)

    # ---- cases and decisions ----

    def add_case(self, case: Case, scored_by: str = "model", details: Optional[Dict[str, Any]] = None,
                 photo_file: Optional[str] = None, patient_id: Optional[str] = None,
                 photo_stats: Optional[Dict[str, float]] = None, consent_training: bool = False) -> None:
        """details = the patient's answers, sex and age; photo_file = the name of the saved photo;
        patient_id = the signed-in patient's Firebase uid (None for the anonymous web form);
        photo_stats = brightness, contrast, sharpness... of the photo, for drift monitoring (src/monitoring);
        consent_training = the patient allowed this case (photo + answers, no name) to be used for training."""
        try:
            with self._lock, self._db:
                self._db.execute(
                    "INSERT INTO cases (case_id, tier, p_urgent, submitted_at, scored_by, details, photo_file, "
                    "patient_id, photo_stats, consent_training) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (case.case_id, case.tier, case.p_urgent, _iso(case.submitted_at), scored_by,
                     json.dumps(details or {}), photo_file, patient_id, json.dumps(photo_stats or {}),
                     int(bool(consent_training))))
        except sqlite3.IntegrityError as exc:
            raise ValueError(f"case {case.case_id} already exists") from exc

    def get_case(self, case_id: str) -> Optional[Dict[str, Any]]:
        """The case with its details, plus decided_at (None while open)."""
        with self._lock:
            row = self._db.execute(
                "SELECT c.*, (SELECT decided_at FROM decisions d WHERE d.case_id = c.case_id) AS decided_at "
                "FROM cases c WHERE c.case_id = ?", (case_id,)).fetchone()
        return None if row is None else self._case(row)

    @staticmethod
    def _case(row: sqlite3.Row) -> Dict[str, Any]:
        found = dict(row)
        found["details"] = json.loads(found["details"])
        found["photo_stats"] = json.loads(found.get("photo_stats") or "{}")
        found["consent_training"] = bool(found.get("consent_training"))
        return found

    def set_training_consent(self, case_id: str, allowed: bool) -> bool:
        """The patient changes their mind; False if there is no such case. Applies to every later export."""
        with self._lock, self._db:
            changed = self._db.execute("UPDATE cases SET consent_training = ? WHERE case_id = ?",
                                       (int(bool(allowed)), case_id)).rowcount
        return changed == 1

    def cases_for_patient(self, patient_id: str) -> List[Dict[str, Any]]:
        """One patient's cases, newest first."""
        with self._lock:
            rows = self._db.execute(
                "SELECT c.*, (SELECT decided_at FROM decisions d WHERE d.case_id = c.case_id) AS decided_at "
                "FROM cases c WHERE c.patient_id = ? ORDER BY c.submitted_at DESC, c.case_id",
                (patient_id,)).fetchall()
        return [self._case(r) for r in rows]

    def open_case_records(self) -> List[Dict[str, Any]]:
        """Every open case with its details (answers, sex, age), oldest first: what the review queue shows."""
        with self._lock:
            rows = self._db.execute("SELECT *, NULL AS decided_at FROM cases WHERE status = 'open' "
                                    "ORDER BY submitted_at, case_id").fetchall()
        return [self._case(r) for r in rows]

    def case_records_since(self, since: datetime) -> List[Dict[str, Any]]:
        """Every case (open or closed) sent at or after `since`, oldest first: what drift monitoring reads."""
        with self._lock:
            rows = self._db.execute(
                "SELECT c.*, (SELECT decided_at FROM decisions d WHERE d.case_id = c.case_id) AS decided_at "
                "FROM cases c WHERE c.submitted_at >= ? ORDER BY c.submitted_at, c.case_id", (_iso(since),)).fetchall()
        return [self._case(r) for r in rows]

    def open_cases(self) -> List[Case]:
        with self._lock:
            rows = self._db.execute(
                "SELECT case_id, tier, p_urgent, submitted_at FROM cases WHERE status = 'open' "
                "ORDER BY submitted_at, case_id").fetchall()
        return [Case(r["case_id"], r["tier"], r["p_urgent"], datetime.fromisoformat(r["submitted_at"])) for r in rows]

    def decide(self, case_id: str, final_tier: str, now: Optional[datetime] = None,
               doctor_id: Optional[str] = None) -> Dict[str, Any]:
        """The dermatologist's decision: records it (and who made it) next to the model's tier and closes the case."""
        if final_tier not in TIERS:
            raise ValueError(f"final_tier must be one of {TIERS}, got {final_tier!r}")
        with self._lock, self._db:
            row = self._db.execute("SELECT tier, status FROM cases WHERE case_id = ?", (case_id,)).fetchone()
            if row is None:
                raise KeyError(case_id)
            if row["status"] != "open":
                raise ValueError(f"case {case_id} is already closed")
            agreed = row["tier"] == final_tier
            self._db.execute(
                "INSERT INTO decisions (case_id, model_tier, final_tier, agreed, decided_at, doctor_id) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (case_id, row["tier"], final_tier, int(agreed), _iso(_now(now)), doctor_id))
            self._db.execute("UPDATE cases SET status = 'closed' WHERE case_id = ?", (case_id,))
        return {"case_id": case_id, "model_tier": row["tier"], "final_tier": final_tier, "agreed": agreed}

    def decisions(self) -> List[Dict[str, Any]]:
        """Every decision, oldest first (for reports and retraining labels)."""
        with self._lock:
            rows = self._db.execute("SELECT case_id, model_tier, final_tier, agreed, decided_at, doctor_id "
                                    "FROM decisions ORDER BY decided_at, id").fetchall()
        return [{**dict(r), "agreed": bool(r["agreed"])} for r in rows]

    def override_rate(self) -> Optional[float]:
        """Share of decisions where the doctor changed the model's tier (None before any decision)."""
        with self._lock:
            row = self._db.execute("SELECT COUNT(*) AS n, SUM(1 - agreed) AS changed FROM decisions").fetchone()
        return None if row["n"] == 0 else row["changed"] / row["n"]

    def stats(self, now: datetime) -> Dict[str, Any]:
        """Numbers for /metrics: totals, who scored them, the open queue and decisions."""
        with self._lock:
            by_scorer = {r["scored_by"]: r["n"] for r in self._db.execute(
                "SELECT scored_by, COUNT(*) AS n FROM cases GROUP BY scored_by")}
            decisions = self._db.execute("SELECT COUNT(*) AS n FROM decisions").fetchone()["n"]
        return summarise(by_scorer, decisions, self.override_rate(), self.open_cases(), now)

    # ---- accounts and phones ----

    def upsert_user(self, uid: str, role: str, email: Optional[str] = None, name: Optional[str] = None,
                    now: Optional[datetime] = None) -> Tuple[Dict[str, Any], bool]:
        """Create the account record, or update its role / email / name. Returns (user, created)."""
        with self._lock, self._db:
            existed = self._db.execute("SELECT 1 FROM users WHERE uid = ?", (uid,)).fetchone() is not None
            if existed:
                self._db.execute("UPDATE users SET role = ?, email = COALESCE(?, email), name = COALESCE(?, name) "
                                 "WHERE uid = ?", (role, email, name, uid))
            else:
                self._db.execute("INSERT INTO users (uid, role, email, name, created_at) VALUES (?, ?, ?, ?, ?)",
                                 (uid, role, email, name, _iso(_now(now))))
        return self.get_user(uid), not existed

    def get_user(self, uid: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            row = self._db.execute("SELECT * FROM users WHERE uid = ?", (uid,)).fetchone()
        return None if row is None else dict(row)

    def add_device(self, token: str, uid: str, platform: Optional[str] = None, now: Optional[datetime] = None) -> None:
        """Remember a phone's push token for this account (a token that moves to another account moves with it)."""
        with self._lock, self._db:
            self._db.execute("INSERT INTO devices (token, uid, platform, updated_at) VALUES (?, ?, ?, ?) "
                             "ON CONFLICT(token) DO UPDATE SET uid = excluded.uid, platform = excluded.platform, "
                             "updated_at = excluded.updated_at", (token, uid, platform, _iso(_now(now))))

    def remove_device(self, token: str, uid: Optional[str] = None) -> bool:
        """Forget a push token; with uid, only if it belongs to that account. True if one was removed."""
        with self._lock, self._db:
            if uid is None:
                cursor = self._db.execute("DELETE FROM devices WHERE token = ?", (token,))
            else:
                cursor = self._db.execute("DELETE FROM devices WHERE token = ? AND uid = ?", (token, uid))
        return cursor.rowcount > 0

    def device_tokens(self, uid: str) -> List[str]:
        with self._lock:
            rows = self._db.execute("SELECT token FROM devices WHERE uid = ? ORDER BY updated_at", (uid,)).fetchall()
        return [r["token"] for r in rows]


def summarise(by_scorer: Dict[str, int], decisions: int, override_rate: Optional[float],
              open_cases: List[Case], now: datetime) -> Dict[str, Any]:
    """The stats dict both stores return."""
    waits = [days_waiting(c, now) for c in open_cases]
    return {
        "received": sum(by_scorer.values()),
        "scored_by": by_scorer,
        "open_by_tier": {t: sum(1 for c in open_cases if c.tier == t) for t in TIERS},
        "oldest_open_days": max(waits) if waits else 0.0,
        "decisions": decisions,
        "override_rate": override_rate,
    }
