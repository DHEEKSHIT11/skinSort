"""Review-queue endpoints: patients submit cases, dermatologists see the ranked queue and decide.

The patient side never gets a score, a tier or a position in the line. Sending a case needs a
patient account (Firebase sign-in): the case belongs to that patient, who can follow it in the app
or on /my-cases and gets push notifications. Checking a photo (/photo-check) needs no account.
"""
import io
import uuid
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable, Dict, Literal, Optional

from fastapi import BackgroundTasks, Depends, FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import PlainTextResponse, Response
from PIL import Image
from pydantic import BaseModel

from src.queue.ranker import Case, QueueConfig, days_waiting, rank, score
from src.intake.quality import UnreadablePhoto, measure
from src.queue.views import arrange
from src.serving.answers import case_details
from src.serving.auth import require_doctor
from src.serving.identity import User, require_user
from src.serving.notify import notify_patient
from src.serving.photos import media_type
from src.serving.services import case_store, photo_store, push_sender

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

    def store():
        return case_store(app)

    def config() -> QueueConfig:
        if getattr(app.state, "queue_config", None) is None:
            app.state.queue_config = QueueConfig.load()
        return app.state.queue_config

    @app.post("/cases", status_code=201)
    async def submit_case(background: BackgroundTasks, photo: UploadFile = File(...), q_itch: Optional[str] = Form(None),
                          q_grew: Optional[str] = Form(None), q_hurt: Optional[str] = Form(None),
                          q_changed: Optional[str] = Form(None), q_bleed: Optional[str] = Form(None),
                          q_elevation: Optional[str] = Form(None), sex: Optional[str] = Form(None),
                          age: Optional[str] = Form(None), consent_training: Optional[str] = Form(None),
                          user: User = Depends(require_user)) -> Dict[str, str]:
        data = await photo.read()
        if len(data) > MAX_PHOTO_BYTES:
            raise HTTPException(413, "photo is too large (limit 10 MB)")
        extension = photo_extension(data)
        answers = {"q_itch": q_itch, "q_grew": q_grew, "q_hurt": q_hurt, "q_changed": q_changed,
                   "q_bleed": q_bleed, "q_elevation": q_elevation}
        details = case_details(answers, sex, age)   # checked even when the model is down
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
        patient_id = user.uid
        photos = photo_store(app)
        photos.save(photo_file, data)
        try:
            store().add_case(Case(case_id, tier, p_urgent, datetime.now(timezone.utc)), scored_by, details,
                             photo_file, patient_id=patient_id, photo_stats=photo_stats(data),
                             consent_training=agreed(consent_training))
        except Exception:
            photos.delete(photo_file)
            raise
        background.add_task(notify_patient, store(), push_sender(app), patient_id, "case_received", case_id)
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
    def get_queue(sort: Literal["recommended", "severity", "oldest", "pain", "itch"] = Query("recommended"),
                  age: Literal["all", "0-29", "30-44", "45-59", "60-74", "75+", "unknown"] = Query("all")
                  ) -> Dict[str, Any]:
        """Open cases with their answers. Default: the recommended order. sort / age give other views
        (src/queue/views.py); "position" is always the case's place in the recommended order."""
        now = datetime.now(timezone.utc)
        cfg = config()
        records = {r["case_id"]: r for r in store().open_case_records()}
        cases = [Case(r["case_id"], r["tier"], r["p_urgent"], datetime.fromisoformat(r["submitted_at"]))
                 for r in records.values()]
        ranked = rank(cases, cfg, now)
        position = {c.case_id: i + 1 for i, c in enumerate(ranked)}
        by_id = {c.case_id: c for c in ranked}
        shown = arrange([records[c.case_id] for c in ranked], sort, age)
        return {"open_cases": len(ranked),
                "cases": [{"position": position[r["case_id"]], "case_id": r["case_id"], "tier": r["tier"],
                           "p_urgent": round(r["p_urgent"], 4), "score": round(score(by_id[r["case_id"]], cfg, now), 2),
                           "days_waiting": round(days_waiting(by_id[r["case_id"]], now), 2),
                           "submitted_at": by_id[r["case_id"]].submitted_at.isoformat(),
                           "scored_by": r["scored_by"], "details": r["details"]}
                          for r in shown]}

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
    def get_photo(case_id: str) -> Response:
        return photo_response(app, store().get_case(case_id))

    @app.post("/cases/{case_id}/decision")
    def decide(case_id: str, decision: Decision, background: BackgroundTasks,
               doctor_id: Optional[str] = Depends(require_doctor)) -> Dict[str, Any]:
        try:
            result = store().decide(case_id, decision.final_tier, doctor_id=doctor_id)
        except KeyError:
            raise HTTPException(404, f"no case {case_id}") from None
        except ValueError as exc:
            raise HTTPException(409 if "closed" in str(exc) else 422, str(exc)) from exc
        patient_id = (store().get_case(case_id) or {}).get("patient_id")
        if patient_id:
            background.add_task(notify_patient, store(), push_sender(app), patient_id, "case_reviewed", case_id)
        return result


def photo_response(app: FastAPI, found: Optional[Dict[str, Any]]) -> Response:
    """The case's photo, or 404 when the case or its photo is missing."""
    data = photo_store(app).load(found["photo_file"]) if found and found.get("photo_file") else None
    if data is None:
        raise HTTPException(404, "no photo for this case")
    return Response(content=data, media_type=media_type(found["photo_file"]))


def agreed(value: Optional[str]) -> bool:
    """An opt-in box: only an explicit yes counts; missing or anything else is no."""
    return str(value or "").strip().lower() in ("yes", "true", "1", "on")


def photo_stats(data: bytes) -> Optional[Dict[str, float]]:
    """The photo's size, brightness, contrast and sharpness, kept with the case so drift monitoring
    (src/monitoring) can compare new photos with the training photos without reading the photos."""
    try:
        return {k: round(float(v), 3) for k, v in measure(data).items()}
    except UnreadablePhoto:
        return None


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
