"""SkinSort triage API (serving stage of docker/Dockerfile).

Loads the exported Production model (MLflow pyfunc from src/serving/triage_model.py)
and serves:

    GET  /health   model info
    POST /triage   multipart form: photo (image file) + optional answers
                   q_grew, q_changed, q_bleed, q_elevation as yes / no, and q_itch, q_hurt as
                   0-10 (or yes / no); leave out or empty = not answered (src/serving/answers.py).
                   Optional sex (female / male) and age (years), used for the per-group urgent
                   thresholds (bias mitigation)

    MODEL_DIR=models/triage_model uvicorn src.serving.app:app --port 8080

MODEL_DIR is a folder made by `python -m src.training.registry export`.
"""
import json
import logging
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from src.serving.answers import ANSWERS, parse_age, parse_answer, parse_sex
from src.serving.intake_routes import add_intake_routes
from src.serving.patient_routes import add_patient_routes
from src.serving.queue_routes import add_queue_routes
from src.serving.web_routes import add_web_routes

# our own log lines (pushes, emails) next to uvicorn's, so Cloud Logging shows them
_log = logging.getLogger("skinsort")
if not _log.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("%(levelname)s %(name)s: %(message)s"))
    _log.addHandler(_handler)
    _log.setLevel(logging.INFO)

app = FastAPI(title="SkinSort triage", version="1.0")
_state: Dict[str, Any] = {}


def model_dir() -> Path:
    return Path(os.environ.get("MODEL_DIR", "models/triage_model"))


def get_model():
    if "model" not in _state:
        import mlflow.pyfunc
        path = model_dir()
        if not (path / "MLmodel").exists():
            raise HTTPException(503, f"no model at {path}; run `python -m src.training.registry export`")
        _state["model"] = mlflow.pyfunc.load_model(str(path))
        info = path / "model_info.json"
        _state["info"] = json.loads(info.read_text()) if info.exists() else {}
    return _state["model"]


@app.get("/health")
def health() -> Dict[str, Any]:
    # The app is alive even when the model is missing; say so instead of failing.
    try:
        get_model()
    except Exception:
        pass
    return {"status": "ok", "model_loaded": "model" in _state,
            "model": _state.get("info", {})}


@app.post("/triage")
async def triage(photo: UploadFile = File(...), q_itch: Optional[str] = Form(None),
                 q_grew: Optional[str] = Form(None), q_hurt: Optional[str] = Form(None),
                 q_changed: Optional[str] = Form(None), q_bleed: Optional[str] = Form(None),
                 q_elevation: Optional[str] = Form(None), sex: Optional[str] = Form(None),
                 age: Optional[str] = Form(None)) -> Dict[str, Any]:
    model = get_model()
    answers = dict(zip(ANSWERS, [q_itch, q_grew, q_hurt, q_changed, q_bleed, q_elevation]))
    person = {k: v for k, v in (("sex", parse_sex(sex)), ("age", parse_age(age))) if v is not None}
    suffix = Path(photo.filename or "photo.jpg").suffix or ".jpg"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(await photo.read())
        tmp_path = tmp.name
    try:
        row = {"image_path": tmp_path, **{k: parse_answer(v, k) for k, v in answers.items()}, **person}
        try:
            out = model.predict(pd.DataFrame([row])).iloc[0]
        except Exception as exc:                       # unreadable image, etc.
            raise HTTPException(400, f"could not score the photo: {exc}") from exc
    finally:
        os.remove(tmp_path)
    return {"triage": str(out["triage"]), "urgent": bool(out["urgent"]),
            "probabilities": {k[2:]: round(float(out[k]), 4) for k in out.index if k.startswith("p_")},
            "urgent_threshold": round(float(out["tau"]), 4) if "tau" in out.index else None,
            "unanswered": [k for k, v in row.items() if k in ANSWERS and np.isnan(v)]}


add_queue_routes(app, triage)
add_intake_routes(app)
add_patient_routes(app)
add_web_routes(app)
