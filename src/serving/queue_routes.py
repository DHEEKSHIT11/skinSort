"""Review-queue endpoints: patients submit cases, dermatologists see the ranked queue and decide.

The patient side never gets a score, a tier or a position in the line.
"""
import io
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, Optional

from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, PlainTextResponse
from PIL import Image
from pydantic import BaseModel

from src.queue.ranker import Case, QueueConfig, days_waiting, rank, score
from src.queue.store import CaseStore
from src.serving.auth import require_doctor

MAX_PHOTO_BYTES = 10 * 1024 * 1024
PHOTO_FORMATS = {"JPEG": ".jpg", "PNG": ".png"}


class Decision(BaseModel):
    final_tier: str


def photo_extension(data: bytes) -> str:
    """File extension for a real JPEG or PNG; anything else is rejected."""
    try:
        with Image.open(io.BytesIO(data)) as img:
            img.verify()
            image_format = img.format
    except Exception:
        raise HTTPException(400, "could not read the photo") from None
    if image_format not in PHOTO_FORMATS:
        raise HTTPException(415, "photo must be a JPEG or PNG")
    return PHOTO_FORMATS[image_format]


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

    def photos_dir() -> Path:
        return Path(os.environ.get("QUEUE_PHOTOS", "queue_photos"))

    @app.post("/cases", status_code=201)
    async def submit_case(photo: UploadFile = File(...), q_itch: Optional[str] = Form(None),
                          q_grew: Optional[str] = Form(None), q_hurt: Optional[str] = Form(None),
                          q_changed: Optional[str] = Form(None), q_bleed: Optional[str] = Form(None),
                          q_elevation: Optional[str] = Form(None), sex: Optional[str] = Form(None),
                          age: Optional[str] = Form(None)) -> Dict[str, str]:
        data = await photo.read()
        if len(data) > MAX_PHOTO_BYTES:
            raise HTTPException(413, "photo is too large (limit 10 MB)")
        extension = photo_extension(data)
        await photo.seek(0)                 # the scorer reads the photo again
        try:
            result = await score_photo(photo=photo, q_itch=q_itch, q_grew=q_grew, q_hurt=q_hurt, q_changed=q_changed,
                                       q_bleed=q_bleed, q_elevation=q_elevation, sex=sex, age=age)
            tier, p_urgent, scored_by = result["triage"], result["probabilities"]["urgent"], "model"
        except HTTPException as exc:
            if exc.status_code != 503:      # a bad answer is the patient's to fix
                raise
            tier, p_urgent, scored_by = "priority", 0.0, "fallback"   # model down: first come, first served
        case_id = uuid.uuid4().hex[:12]
        photo_file = f"{case_id}{extension}"        # built by us, never from the uploaded filename
        details = {k: v for k, v in {"q_itch": q_itch, "q_grew": q_grew, "q_hurt": q_hurt, "q_changed": q_changed,
                                     "q_bleed": q_bleed, "q_elevation": q_elevation, "sex": sex, "age": age}.items()
                   if v not in (None, "")}
        photos_dir().mkdir(parents=True, exist_ok=True)
        (photos_dir() / photo_file).write_bytes(data)
        try:
            store().add_case(Case(case_id, tier, p_urgent, datetime.now(timezone.utc)), scored_by, details, photo_file)
        except Exception:
            (photos_dir() / photo_file).unlink(missing_ok=True)
            raise
        return {"case_id": case_id, "status": "received"}

    @app.get("/metrics", response_class=PlainTextResponse)
    def metrics() -> str:
        return render_metrics(store().stats(datetime.now(timezone.utc)))

    @app.get("/queue/stats", dependencies=[Depends(require_doctor)])
    def queue_stats() -> Dict[str, Any]:
        """The numbers behind /metrics, as JSON for the review page's summary."""
        stats = store().stats(datetime.now(timezone.utc))
        rate = stats["override_rate"]
        return {**stats, "oldest_open_days": round(stats["oldest_open_days"], 2),
                "override_rate": None if rate is None else round(rate, 4)}

    @app.get("/queue", dependencies=[Depends(require_doctor)])
    def get_queue() -> Dict[str, Any]:
        now = datetime.now(timezone.utc)
        cfg = config()
        ranked = rank(store().open_cases(), cfg, now)
        return {"open_cases": len(ranked),
                "cases": [{"position": i + 1, "case_id": c.case_id, "tier": c.tier,
                           "p_urgent": round(c.p_urgent, 4), "score": round(score(c, cfg, now), 2),
                           "days_waiting": round(days_waiting(c, now), 2), "submitted_at": c.submitted_at.isoformat()}
                          for i, c in enumerate(ranked)]}

    @app.get("/cases/{case_id}", dependencies=[Depends(require_doctor)])
    def get_case(case_id: str) -> Dict[str, Any]:
        found = store().get_case(case_id)
        if found is None:
            raise HTTPException(404, f"no case {case_id}")
        return {"case_id": found["case_id"], "status": found["status"], "tier": found["tier"],
                "p_urgent": found["p_urgent"], "scored_by": found["scored_by"],
                "submitted_at": found["submitted_at"], "details": found["details"],
                "photo_url": f"/cases/{case_id}/photo"}

    @app.get("/cases/{case_id}/photo", dependencies=[Depends(require_doctor)])
    def get_photo(case_id: str):
        found = store().get_case(case_id)
        path = photos_dir() / found["photo_file"] if found and found["photo_file"] else None
        if path is None or not path.is_file():
            raise HTTPException(404, "no photo for this case")
        return FileResponse(path)

    @app.post("/cases/{case_id}/decision", dependencies=[Depends(require_doctor)])
    def decide(case_id: str, decision: Decision) -> Dict[str, Any]:
        try:
            return store().decide(case_id, decision.final_tier)
        except KeyError:
            raise HTTPException(404, f"no case {case_id}") from None
        except ValueError as exc:
            raise HTTPException(409 if "closed" in str(exc) else 422, str(exc)) from exc


def render_metrics(stats: Dict[str, Any]) -> str:
    """Prometheus text format, written by hand: a handful of lines, no extra library."""
    lines = []

    def metric(name, kind, help_text, samples):
        lines.append(f"# HELP {name} {help_text}")
        lines.append(f"# TYPE {name} {kind}")
        lines.extend(f"{name}{labels} {value}" for labels, value in samples)

    metric("skinsort_cases_received_total", "counter", "Cases received.", [("", stats["received"])])
    metric("skinsort_cases_scored_total", "counter", "Cases by who scored them (model or fallback).",
           [(f'{{scorer="{s}"}}', stats["scored_by"].get(s, 0)) for s in ("model", "fallback")])
    metric("skinsort_queue_open_cases", "gauge", "Open cases waiting for review, by tier.",
           [(f'{{tier="{t}"}}', n) for t, n in stats["open_by_tier"].items()])
    metric("skinsort_queue_oldest_open_days", "gauge", "Days the longest-waiting open case has waited.",
           [("", round(stats["oldest_open_days"], 3))])
    metric("skinsort_decisions_total", "counter", "Dermatologist decisions recorded.",
           [("", stats["decisions"])])
    if stats["override_rate"] is not None:
        metric("skinsort_override_rate", "gauge", "Share of decisions that changed the model's tier.",
               [("", round(stats["override_rate"], 4))])
    return "\n".join(lines) + "\n"
