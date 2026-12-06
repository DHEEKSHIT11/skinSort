"""Firestore storage with the same methods as CaseStore (src/queue/store.py), for the cloud.

Cloud Run replaces its disk on every deploy, so the SQLite file would be lost; Firestore keeps
cases, decisions, accounts and phones between deploys. Only the server reads and writes it (the
database rules deny all access from phones and browsers, see firestore.rules).

Collections: cases/{case_id}, decisions/{auto id}, users/{uid}, devices/{sha256 of push token}.
Tests run it against the Firestore emulator (FIRESTORE_EMULATOR_HOST), see tests/test_store_contract.py.
"""
import hashlib
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from google.api_core.exceptions import AlreadyExists
from google.cloud import firestore
from google.cloud.firestore_v1.base_query import FieldFilter

from src.queue.ranker import TIERS, Case
from src.queue.store import summarise


def _utc(value: datetime) -> datetime:
    return value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value.astimezone(timezone.utc)


def _iso(value: Optional[datetime]) -> Optional[str]:
    return None if value is None else _utc(value).isoformat()


def _now(now: Optional[datetime]) -> datetime:
    return _utc(now or datetime.now(timezone.utc))


class FirestoreCaseStore:
    """FirestoreCaseStore(project="skinsort-512623"); prefix keeps test runs apart in one database."""

    def __init__(self, project: Optional[str] = None, client: Optional[firestore.Client] = None, prefix: str = ""):
        self._db = client or firestore.Client(project=project)
        self._cases = self._db.collection(prefix + "cases")
        self._decisions = self._db.collection(prefix + "decisions")
        self._users = self._db.collection(prefix + "users")
        self._devices = self._db.collection(prefix + "devices")

    # ---- cases and decisions ----

    def add_case(self, case: Case, scored_by: str = "model", details: Optional[Dict[str, Any]] = None,
                 photo_file: Optional[str] = None, patient_id: Optional[str] = None,
                 photo_stats: Optional[Dict[str, float]] = None, consent_training: bool = False) -> None:
        try:
            self._cases.document(case.case_id).create({
                "tier": case.tier, "p_urgent": float(case.p_urgent), "submitted_at": _utc(case.submitted_at),
                "scored_by": scored_by, "status": "open", "details": details or {}, "photo_file": photo_file,
                "patient_id": patient_id, "decided_at": None, "photo_stats": photo_stats or {},
                "consent_training": bool(consent_training)})
        except AlreadyExists as exc:
            raise ValueError(f"case {case.case_id} already exists") from exc

    @staticmethod
    def _case(snap) -> Dict[str, Any]:
        d = snap.to_dict()
        return {"case_id": snap.id, "tier": d["tier"], "p_urgent": d["p_urgent"],
                "submitted_at": _iso(d["submitted_at"]), "scored_by": d["scored_by"], "status": d["status"],
                "details": d.get("details") or {}, "photo_file": d.get("photo_file"),
                "patient_id": d.get("patient_id"), "decided_at": _iso(d.get("decided_at")),
                "photo_stats": d.get("photo_stats") or {}, "consent_training": bool(d.get("consent_training"))}

    def get_case(self, case_id: str) -> Optional[Dict[str, Any]]:
        snap = self._cases.document(case_id).get()
        return self._case(snap) if snap.exists else None

    def set_training_consent(self, case_id: str, allowed: bool) -> bool:
        ref = self._cases.document(case_id)
        if not ref.get().exists:
            return False
        ref.update({"consent_training": bool(allowed)})
        return True

    def cases_for_patient(self, patient_id: str) -> List[Dict[str, Any]]:
        # sorted here rather than in the query, so no composite index is needed
        found = [self._case(s) for s in self._cases.where(filter=FieldFilter("patient_id", "==", patient_id)).stream()]
        found.sort(key=lambda c: c["case_id"])
        found.sort(key=lambda c: c["submitted_at"], reverse=True)
        return found

    def open_case_records(self) -> List[Dict[str, Any]]:
        found = [self._case(s) for s in self._cases.where(filter=FieldFilter("status", "==", "open")).stream()]
        return sorted(found, key=lambda c: (c["submitted_at"], c["case_id"]))

    def case_records_since(self, since: datetime) -> List[Dict[str, Any]]:
        query = self._cases.where(filter=FieldFilter("submitted_at", ">=", _utc(since)))   # one field: no extra index
        return sorted((self._case(s) for s in query.stream()), key=lambda c: (c["submitted_at"], c["case_id"]))

    def open_cases(self) -> List[Case]:
        snaps = self._cases.where(filter=FieldFilter("status", "==", "open")).stream()
        cases = [Case(s.id, d["tier"], d["p_urgent"], _utc(d["submitted_at"])) for s in snaps for d in [s.to_dict()]]
        return sorted(cases, key=lambda c: (c.submitted_at, c.case_id))

    def decide(self, case_id: str, final_tier: str, now: Optional[datetime] = None,
               doctor_id: Optional[str] = None) -> Dict[str, Any]:
        if final_tier not in TIERS:
            raise ValueError(f"final_tier must be one of {TIERS}, got {final_tier!r}")
        case_ref, decision_ref, decided_at = self._cases.document(case_id), self._decisions.document(), _now(now)

        @firestore.transactional
        def run(transaction) -> Dict[str, Any]:
            snap = case_ref.get(transaction=transaction)
            if not snap.exists:
                raise KeyError(case_id)
            case = snap.to_dict()
            if case["status"] != "open":
                raise ValueError(f"case {case_id} is already closed")
            agreed = case["tier"] == final_tier
            transaction.set(decision_ref, {"case_id": case_id, "model_tier": case["tier"], "final_tier": final_tier,
                                           "agreed": agreed, "decided_at": decided_at, "doctor_id": doctor_id})
            transaction.update(case_ref, {"status": "closed", "decided_at": decided_at})
            return {"case_id": case_id, "model_tier": case["tier"], "final_tier": final_tier, "agreed": agreed}

        return run(self._db.transaction())

    def decisions(self) -> List[Dict[str, Any]]:
        rows = [s.to_dict() for s in self._decisions.stream()]
        rows.sort(key=lambda r: r["decided_at"])
        return [{"case_id": r["case_id"], "model_tier": r["model_tier"], "final_tier": r["final_tier"],
                 "agreed": bool(r["agreed"]), "decided_at": _iso(r["decided_at"]), "doctor_id": r.get("doctor_id")}
                for r in rows]

    @staticmethod
    def _count(query) -> int:
        return int(query.count(alias="n").get()[0][0].value)

    def override_rate(self) -> Optional[float]:
        total = self._count(self._decisions)
        if total == 0:
            return None
        return self._count(self._decisions.where(filter=FieldFilter("agreed", "==", False))) / total

    def stats(self, now: datetime) -> Dict[str, Any]:
        by_scorer = {s: self._count(self._cases.where(filter=FieldFilter("scored_by", "==", s)))
                     for s in ("model", "fallback")}
        by_scorer = {s: n for s, n in by_scorer.items() if n}       # like SQLite's GROUP BY: no zero rows
        return summarise(by_scorer, self._count(self._decisions), self.override_rate(), self.open_cases(), now)

    # ---- accounts and phones ----

    def upsert_user(self, uid: str, role: str, email: Optional[str] = None, name: Optional[str] = None,
                    now: Optional[datetime] = None) -> Tuple[Dict[str, Any], bool]:
        ref = self._users.document(uid)
        try:
            ref.create({"role": role, "email": email, "name": name, "created_at": _now(now)})
            created = True
        except AlreadyExists:
            ref.update({"role": role, **({"email": email} if email is not None else {}),
                        **({"name": name} if name is not None else {})})
            created = False
        return self.get_user(uid), created

    def get_user(self, uid: str) -> Optional[Dict[str, Any]]:
        snap = self._users.document(uid).get()
        if not snap.exists:
            return None
        d = snap.to_dict()
        return {"uid": uid, "role": d["role"], "email": d.get("email"), "name": d.get("name"),
                "created_at": _iso(d["created_at"])}

    @staticmethod
    def _device_id(token: str) -> str:
        return hashlib.sha256(token.encode()).hexdigest()      # push tokens are long and may hold any character

    def add_device(self, token: str, uid: str, platform: Optional[str] = None, now: Optional[datetime] = None) -> None:
        self._devices.document(self._device_id(token)).set(
            {"token": token, "uid": uid, "platform": platform, "updated_at": _now(now)})

    def remove_device(self, token: str, uid: Optional[str] = None) -> bool:
        ref = self._devices.document(self._device_id(token))
        snap = ref.get()
        if not snap.exists or (uid is not None and snap.to_dict()["uid"] != uid):
            return False
        ref.delete()
        return True

    def device_tokens(self, uid: str) -> List[str]:
        rows = [s.to_dict() for s in self._devices.where(filter=FieldFilter("uid", "==", uid)).stream()]
        return [r["token"] for r in sorted(rows, key=lambda r: r["updated_at"])]
