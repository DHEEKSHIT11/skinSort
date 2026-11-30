"""Review-queue endpoints: patients submit cases, dermatologists see the ranked queue and decide.

The patient side never gets a score, a tier or a position in the line.
"""
import os
import uuid
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable, Dict, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from pydantic import BaseModel

from src.queue.ranker import Case, QueueConfig, days_waiting, rank, score
from src.queue.store import CaseStore


class Decision(BaseModel):
    final_tier: str


def add_queue_routes(app: FastAPI, score_photo: Callable[..., Awaitable[Dict[str, Any]]]) -> None:
    """Add the queue endpoints to the API. score_photo is the /triage function (photo + answers -> tier)."""

    def store() -> CaseStore:
        if getattr(app.state, "queue_store", None) is None:
            app.state.queue_store = CaseStore(os.environ.get("QUEUE_DB", "queue.db"))
        return app.state.queue_store

    def config() -> QueueConfig:
        if getattr(app.state, "queue_config", None) is None:
            app.state.queue_config = QueueConfig.load()
        return app.state.queue_config

    @app.post("/cases", status_code=201)
    async def submit_case(photo: UploadFile = File(...), q_itch: Optional[str] = Form(None),
                          q_grew: Optional[str] = Form(None), q_hurt: Optional[str] = Form(None),
                          q_changed: Optional[str] = Form(None), q_bleed: Optional[str] = Form(None),
                          q_elevation: Optional[str] = Form(None), sex: Optional[str] = Form(None),
                          age: Optional[str] = Form(None)) -> Dict[str, str]:
        try:
            result = await score_photo(photo=photo, q_itch=q_itch, q_grew=q_grew, q_hurt=q_hurt, q_changed=q_changed,
                                       q_bleed=q_bleed, q_elevation=q_elevation, sex=sex, age=age)
            tier, p_urgent, scored_by = result["triage"], result["probabilities"]["urgent"], "model"
        except HTTPException as exc:
            if exc.status_code != 503:      # a bad photo or answer is the patient's to fix
                raise
            tier, p_urgent, scored_by = "priority", 0.0, "fallback"   # model down: first come, first served
        case_id = uuid.uuid4().hex[:12]
        store().add_case(Case(case_id, tier, p_urgent, datetime.now(timezone.utc)), scored_by)
        return {"case_id": case_id, "status": "received"}

    @app.get("/queue")
    def get_queue() -> Dict[str, Any]:
        now = datetime.now(timezone.utc)
        cfg = config()
        ranked = rank(store().open_cases(), cfg, now)
        return {"open_cases": len(ranked),
                "cases": [{"position": i + 1, "case_id": c.case_id, "tier": c.tier,
                           "p_urgent": round(c.p_urgent, 4), "score": round(score(c, cfg, now), 2),
                           "days_waiting": round(days_waiting(c, now), 2), "submitted_at": c.submitted_at.isoformat()}
                          for i, c in enumerate(ranked)]}

    @app.post("/cases/{case_id}/decision")
    def decide(case_id: str, decision: Decision) -> Dict[str, Any]:
        try:
            return store().decide(case_id, decision.final_tier)
        except KeyError:
            raise HTTPException(404, f"no case {case_id}") from None
        except ValueError as exc:
            raise HTTPException(409 if "closed" in str(exc) else 422, str(exc)) from exc
