"""Production-facing SkinSort inference API.

The API keeps the model and the scheduling policy separate:

* ``POST /v1/triage`` accepts one image and intake answers, runs the shipped
  image/fusion model, then ranks that case through the queue policy.
* ``POST /v1/queue/rank`` ranks already-scored cases without touching image
  data. This is useful when a clinic stores images in a separate service.

Images are written to a short-lived temporary file and removed immediately
after inference. The service does not persist uploaded images or patient
answers.
"""

from __future__ import annotations

import os
import tempfile
import logging
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse, PlainTextResponse
from pydantic import BaseModel, Field
from PIL import Image, UnidentifiedImageError

from src.queue.ranker import (
    AppointmentRequest,
    QueueRanker,
    RankingConfig,
    SeverityPrediction,
)
from src.serving.triage_model import TriageModel


MODEL_DIR = Path(os.environ.get("SKINSORT_MODEL_DIR", "artifacts/phone_fusion"))
MAX_IMAGE_BYTES = int(os.environ.get("SKINSORT_MAX_IMAGE_BYTES", str(10 * 1024 * 1024)))
MIN_IMAGE_SIDE = int(os.environ.get("SKINSORT_MIN_IMAGE_SIDE", "64"))
MODEL_VERSION = os.environ.get("SKINSORT_MODEL_VERSION", "phone-fusion-local")
LOGGER = logging.getLogger("skinsort.api")
REQUESTS_TOTAL = 0
ERRORS_TOTAL = 0


class QueueCase(BaseModel):
    """A model-scored appointment accepted by the queue endpoint."""

    case_id: str = Field(min_length=1, max_length=128)
    submitted_at: datetime
    p_routine: float = Field(ge=0, le=1)
    p_priority: float = Field(ge=0, le=1)
    p_urgent: float = Field(ge=0, le=1)
    tau: float | None = Field(default=None, ge=0, le=1)
    earliest_at: datetime | None = None
    latest_at: datetime | None = None
    clinician_override: int = Field(default=0, ge=0, le=1)


class QueueRankRequest(BaseModel):
    cases: list[QueueCase] = Field(min_length=1, max_length=500)
    now: datetime | None = None


class ModelService:
    """Load the shipped model once and expose a small, testable service boundary."""

    def __init__(self, model_dir: Path):
        self.model_dir = model_dir
        self.model: TriageModel | None = None
        self.error: str | None = None

    @property
    def expected_files(self) -> tuple[Path, ...]:
        return tuple(self.model_dir / name for name in (
            "backbone.pt", "fusion.pt", "params.yaml", "thresholds.json"
        ))

    def load(self) -> None:
        missing = [str(path) for path in self.expected_files if not path.is_file()]
        if missing:
            self.error = "Missing model files: " + ", ".join(missing)
            return
        try:
            from types import SimpleNamespace

            model = TriageModel()
            model.load_context(SimpleNamespace(artifacts={
                "image_checkpoint": str(self.model_dir / "backbone.pt"),
                "fusion_checkpoint": str(self.model_dir / "fusion.pt"),
                "params": str(self.model_dir / "params.yaml"),
                "group_thresholds": str(self.model_dir / "thresholds.json"),
            }))
            self.model = model
            self.error = None
        except Exception as exc:  # pragma: no cover - exact torch errors vary by host
            self.model = None
            self.error = f"Model load failed: {type(exc).__name__}: {exc}"

    def predict(self, image_path: Path, fields: dict[str, Any]) -> dict[str, Any]:
        if self.model is None:
            raise RuntimeError(self.error or "Model is not loaded")
        row = {"image_path": str(image_path), **fields}
        prediction = self.model.predict(None, pd.DataFrame([row])).iloc[0].to_dict()
        return {key: _json_scalar(value) for key, value in prediction.items()}


service = ModelService(MODEL_DIR)
ranker = QueueRanker(RankingConfig.load())


@asynccontextmanager
async def lifespan(_: FastAPI):
    service.load()
    yield


app = FastAPI(
    title="SkinSort Clinical Queue Decision Support",
    version="1.0.0",
    description=(
        "Severity estimation and explainable appointment queue prioritization. "
        "The output is decision support and requires clinician review."
    ),
    lifespan=lifespan,
)


@app.middleware("http")
async def request_logging(request: Request, call_next):
    """Emit privacy-safe structured request logs for Cloud Logging."""
    global REQUESTS_TOTAL, ERRORS_TOTAL
    request_id = request.headers.get("x-request-id", str(uuid.uuid4()))
    started = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception:
        ERRORS_TOTAL += 1
        LOGGER.exception("request_failed request_id=%s path=%s", request_id, request.url.path)
        raise
    elapsed_ms = (time.perf_counter() - started) * 1000
    REQUESTS_TOTAL += 1
    if response.status_code >= 400:
        ERRORS_TOTAL += 1
    response.headers["x-request-id"] = request_id
    LOGGER.info(
        "request_complete request_id=%s method=%s path=%s status=%s latency_ms=%.1f model_version=%s",
        request_id, request.method, request.url.path, response.status_code, elapsed_ms, MODEL_VERSION,
    )
    return response


def _json_scalar(value: Any) -> Any:
    """Convert NumPy scalar values into JSON-native values."""
    return value.item() if hasattr(value, "item") else value


def _parse_optional_int(value: str | None, field_name: str) -> int | None:
    if value is None or value == "":
        return None
    try:
        parsed = int(value)
    except ValueError as exc:
        raise HTTPException(422, f"{field_name} must be 0 or 1") from exc
    if parsed not in (0, 1):
        raise HTTPException(422, f"{field_name} must be 0 or 1")
    return parsed


def _parse_optional_float(value: str | None, field_name: str) -> float | None:
    if value is None or value == "":
        return None
    try:
        parsed = float(value)
    except ValueError as exc:
        raise HTTPException(422, f"{field_name} must be numeric") from exc
    if not 0 <= parsed <= 120:
        raise HTTPException(422, f"{field_name} must be between 0 and 120")
    return parsed


def _parse_datetime(value: str | None, field_name: str, required: bool = False) -> datetime | None:
    if value is None or value == "":
        if required:
            raise HTTPException(422, f"{field_name} is required")
        return None
    try:
        return datetime.fromisoformat(value)
    except ValueError as exc:
        raise HTTPException(422, f"{field_name} must be ISO-8601") from exc


def _queue_result(prediction: dict[str, Any], fields: dict[str, Any], now: datetime | None) -> dict[str, Any]:
    submitted_at = _parse_datetime(fields.get("submitted_at"), "submitted_at", required=True)
    request = AppointmentRequest(
        case_id=fields["case_id"],
        submitted_at=submitted_at,
        severity=SeverityPrediction(
            routine=float(prediction["p_routine"]),
            priority=float(prediction["p_priority"]),
            urgent=float(prediction["p_urgent"]),
            calibrated_threshold=float(prediction["tau"]),
        ),
        earliest_at=_parse_datetime(fields.get("earliest_at"), "earliest_at"),
        latest_at=_parse_datetime(fields.get("latest_at"), "latest_at"),
        clinician_override=int(fields.get("clinician_override") or 0),
    )
    ranked = ranker.rank(request, now=now)
    result = {**prediction, **ranked.__dict__}
    result["model_version"] = MODEL_VERSION
    result["review_required"] = True
    result["recommendation"] = (
        "Immediate clinician review" if ranked.safety_override
        else "Schedule according to queue order"
    )
    return {key: _json_scalar(value) for key, value in result.items()}


async def _read_image(upload: UploadFile) -> bytes:
    if upload.content_type not in {"image/jpeg", "image/png", "image/webp"}:
        raise HTTPException(415, "Upload a JPEG, PNG, or WebP image")
    data = await upload.read(MAX_IMAGE_BYTES + 1)
    if len(data) > MAX_IMAGE_BYTES:
        raise HTTPException(413, f"Image exceeds the {MAX_IMAGE_BYTES // (1024 * 1024)} MB limit")
    try:
        with Image.open(__import__("io").BytesIO(data)) as image:
            image.verify()
        with Image.open(__import__("io").BytesIO(data)) as image:
            if min(image.size) < MIN_IMAGE_SIDE:
                raise HTTPException(422, f"Image must be at least {MIN_IMAGE_SIDE}x{MIN_IMAGE_SIDE} pixels")
    except UnidentifiedImageError as exc:
        raise HTTPException(422, "The uploaded file is not a readable image") from exc
    return data


@app.get("/healthz", tags=["system"])
def healthz() -> dict[str, str]:
    return {"status": "ok", "service": "skinsort"}


@app.get("/readyz", tags=["system"])
def readyz() -> JSONResponse:
    if service.model is None:
        return JSONResponse(status_code=503, content={"status": "not_ready", "detail": service.error})
    return JSONResponse(status_code=200, content={
        "status": "ready", "model_version": MODEL_VERSION, "model_dir": str(MODEL_DIR)
    })


@app.get("/metrics", response_class=PlainTextResponse, include_in_schema=False)
def metrics() -> str:
    """Minimal Prometheus-compatible counters for Cloud Monitoring scrapes."""
    return (
        "# HELP skinsort_requests_total Total HTTP requests handled.\n"
        "# TYPE skinsort_requests_total counter\n"
        f"skinsort_requests_total {REQUESTS_TOTAL}\n"
        "# HELP skinsort_request_errors_total Total HTTP requests returning errors.\n"
        "# TYPE skinsort_request_errors_total counter\n"
        f"skinsort_request_errors_total {ERRORS_TOTAL}\n"
    )


@app.post("/v1/triage", tags=["triage"])
async def triage(
    image: UploadFile = File(...),
    case_id: str = Form(...),
    submitted_at: str = Form(...),
    q_itch: str | None = Form(None),
    q_grew: str | None = Form(None),
    q_hurt: str | None = Form(None),
    q_changed: str | None = Form(None),
    q_bleed: str | None = Form(None),
    q_elevation: str | None = Form(None),
    age: str | None = Form(None),
    sex: str | None = Form(None),
    earliest_at: str | None = Form(None),
    latest_at: str | None = Form(None),
    clinician_override: str | None = Form(None),
    now: str | None = Form(None),
) -> dict[str, Any]:
    if not case_id.strip() or len(case_id) > 128:
        raise HTTPException(422, "case_id must be 1-128 characters")
    submitted = _parse_datetime(submitted_at, "submitted_at", required=True)
    current = _parse_datetime(now, "now")
    fields: dict[str, Any] = {
        "case_id": case_id.strip(),
        "submitted_at": submitted_at,
        "earliest_at": earliest_at,
        "latest_at": latest_at,
        "clinician_override": _parse_optional_int(clinician_override, "clinician_override") or 0,
        "age": _parse_optional_float(age, "age"),
        "sex": sex,
    }
    for name, value in {
        "q_itch": q_itch, "q_grew": q_grew, "q_hurt": q_hurt,
        "q_changed": q_changed, "q_bleed": q_bleed, "q_elevation": q_elevation,
    }.items():
        fields[name] = _parse_optional_int(value, name)
    data = await _read_image(image)
    suffix = Path(image.filename or "upload.jpg").suffix.lower()
    suffix = suffix if suffix in {".jpg", ".jpeg", ".png", ".webp"} else ".jpg"
    with tempfile.NamedTemporaryFile(suffix=suffix) as temporary:
        temporary.write(data)
        temporary.flush()
        try:
            prediction = service.predict(Path(temporary.name), fields)
        except RuntimeError as exc:
            raise HTTPException(503, str(exc)) from exc
    return _queue_result(prediction, fields, current)


@app.post("/v1/queue/rank", tags=["queue"])
def queue_rank(payload: QueueRankRequest) -> dict[str, Any]:
    case_ids = [case.case_id.strip() for case in payload.cases]
    if any(not case_id for case_id in case_ids):
        raise HTTPException(422, "case_id must not be blank")
    if len(set(case_ids)) != len(case_ids):
        raise HTTPException(422, "case_id values must be unique")
    requests = []
    for case, case_id in zip(payload.cases, case_ids):
        severity = SeverityPrediction(
            routine=case.p_routine,
            priority=case.p_priority,
            urgent=case.p_urgent,
            calibrated_threshold=case.tau,
        )
        requests.append(AppointmentRequest(
            case_id=case_id,
            submitted_at=case.submitted_at,
            severity=severity,
            earliest_at=case.earliest_at,
            latest_at=case.latest_at,
            clinician_override=case.clinician_override,
        ))
    try:
        ranked = ranker.rank_many(requests, payload.now)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    return {
        "model_version": MODEL_VERSION,
        "review_required": True,
        "queue": [{key: _json_scalar(value) for key, value in row.__dict__.items()} for row in ranked],
    }
