"""SQLite storage for the review queue: cases waiting for a dermatologist, and their decisions."""
import json
import sqlite3
import threading
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from src.queue.ranker import TIERS, Case

SCHEMA = """
CREATE TABLE IF NOT EXISTS cases (
    case_id      TEXT PRIMARY KEY,
    tier         TEXT NOT NULL,
    p_urgent     REAL NOT NULL,
    submitted_at TEXT NOT NULL,
    scored_by    TEXT NOT NULL DEFAULT 'model',
    status       TEXT NOT NULL DEFAULT 'open',
    details      TEXT NOT NULL DEFAULT '{}',
    photo_file   TEXT
);
CREATE TABLE IF NOT EXISTS decisions (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    case_id    TEXT NOT NULL REFERENCES cases(case_id),
    model_tier TEXT NOT NULL,
    final_tier TEXT NOT NULL,
    agreed     INTEGER NOT NULL,
    decided_at TEXT NOT NULL
);
"""


def _iso(value: datetime) -> str:
    """UTC ISO text; a timestamp without a timezone is treated as UTC."""
    value = value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value.astimezone(timezone.utc)
    return value.isoformat()


class CaseStore:
    """Use CaseStore("queue.db") to keep data between restarts; the default ":memory:" forgets everything."""

    def __init__(self, path: str = ":memory:"):
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._lock = threading.Lock()   # the API serves requests from several threads
        with self._lock, self._db:
            self._db.executescript(SCHEMA)

    def add_case(self, case: Case, scored_by: str = "model", details: Optional[Dict[str, Any]] = None,
                 photo_file: Optional[str] = None) -> None:
        """details = the patient's answers, sex and age; photo_file = the name of the saved photo."""
        try:
            with self._lock, self._db:
                self._db.execute(
                    "INSERT INTO cases (case_id, tier, p_urgent, submitted_at, scored_by, details, photo_file) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (case.case_id, case.tier, case.p_urgent, _iso(case.submitted_at), scored_by,
                     json.dumps(details or {}), photo_file))
        except sqlite3.IntegrityError as exc:
            raise ValueError(f"case {case.case_id} already exists") from exc

    def get_case(self, case_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            row = self._db.execute("SELECT * FROM cases WHERE case_id = ?", (case_id,)).fetchone()
        if row is None:
            return None
        found = dict(row)
        found["details"] = json.loads(found["details"])
        return found

    def open_cases(self) -> List[Case]:
        with self._lock:
            rows = self._db.execute(
                "SELECT case_id, tier, p_urgent, submitted_at FROM cases WHERE status = 'open' "
                "ORDER BY submitted_at, case_id").fetchall()
        return [Case(r["case_id"], r["tier"], r["p_urgent"], datetime.fromisoformat(r["submitted_at"])) for r in rows]

    def decide(self, case_id: str, final_tier: str, now: Optional[datetime] = None) -> Dict[str, Any]:
        """The dermatologist's decision: records it next to the model's tier and closes the case."""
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
                "INSERT INTO decisions (case_id, model_tier, final_tier, agreed, decided_at) VALUES (?, ?, ?, ?, ?)",
                (case_id, row["tier"], final_tier, int(agreed), _iso(now or datetime.now(timezone.utc))))
            self._db.execute("UPDATE cases SET status = 'closed' WHERE case_id = ?", (case_id,))
        return {"case_id": case_id, "model_tier": row["tier"], "final_tier": final_tier, "agreed": agreed}

    def override_rate(self) -> Optional[float]:
        """Share of decisions where the doctor changed the model's tier (None before any decision)."""
        with self._lock:
            row = self._db.execute("SELECT COUNT(*) AS n, SUM(1 - agreed) AS changed FROM decisions").fetchone()
        return None if row["n"] == 0 else row["changed"] / row["n"]

    def stats(self, now: datetime) -> Dict[str, Any]:
        """Numbers for /metrics: totals, who scored them, the open queue and decisions."""
        from src.queue.ranker import TIERS, days_waiting
        with self._lock:
            by_scorer = {r["scored_by"]: r["n"] for r in self._db.execute(
                "SELECT scored_by, COUNT(*) AS n FROM cases GROUP BY scored_by")}
            decisions = self._db.execute("SELECT COUNT(*) AS n FROM decisions").fetchone()["n"]
        open_cases = self.open_cases()
        waits = [days_waiting(c, now) for c in open_cases]
        return {
            "received": sum(by_scorer.values()),
            "scored_by": by_scorer,
            "open_by_tier": {t: sum(1 for c in open_cases if c.tier == t) for t in TIERS},
            "oldest_open_days": max(waits) if waits else 0.0,
            "decisions": decisions,
            "override_rate": self.override_rate(),
        }
