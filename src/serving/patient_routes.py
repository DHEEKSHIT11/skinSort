"""Endpoints for a signed-in patient (the mobile app): their account, their phones, their cases.

Every route needs `Authorization: Bearer <Firebase ID token>`. A patient only ever sees their own
cases, and only their status: never the tier, the model's score or a place in the queue.
See docs/api.md for the full contract.
"""
from typing import Any, Dict, List, Literal, Optional

from fastapi import BackgroundTasks, Depends, FastAPI, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel, Field

from src.serving.identity import User, require_user
from src.serving.notify import send_verification
from src.serving.queue_routes import photo_response
from src.serving.services import case_store, email_sender


class Profile(BaseModel):
    name: Optional[str] = Field(None, max_length=80)


class TrainingConsent(BaseModel):
    """May this case (photo + answers, without name or e-mail) be used to improve the model?"""
    training: bool


class Device(BaseModel):
    token: str = Field(..., min_length=20, max_length=4096)          # the FCM registration token
    platform: Literal["android", "ios", "web"] = "android"


def patient_view(case: Dict[str, Any]) -> Dict[str, Any]:
    """What a patient may see about their own case."""
    reviewed = case["status"] != "open"
    return {"case_id": case["case_id"], "submitted_at": case["submitted_at"],
            "status": "reviewed" if reviewed else "waiting", "reviewed_at": case.get("decided_at"),
            "answers": case["details"], "photo_url": f"/me/cases/{case['case_id']}/photo",
            "consent_training": bool(case.get("consent_training"))}


def add_patient_routes(app: FastAPI) -> None:

    def profile(user: User, stored: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        return {"uid": user.uid, "role": user.role, "email": user.email, "email_verified": user.email_verified,
                "name": (stored or {}).get("name"), "registered": stored is not None,
                "created_at": (stored or {}).get("created_at")}

    @app.post("/me")
    def register(background: BackgroundTasks, body: Optional[Profile] = None,
                 user: User = Depends(require_user)) -> Dict[str, Any]:
        """Create (or update) the account record after signing up. The first time, Firebase sends
        the "verify your email" message: the registration acknowledgement."""
        stored, created = case_store(app).upsert_user(user.uid, user.role, user.email, body.name if body else None)
        if created and user.email and not user.email_verified:
            background.add_task(send_verification, email_sender(app), user.token, user.email)
        return {**profile(user, stored), "created": created}

    @app.get("/me")
    def me(user: User = Depends(require_user)) -> Dict[str, Any]:
        return profile(user, case_store(app).get_user(user.uid))

    @app.post("/me/devices")
    def add_device(device: Device, user: User = Depends(require_user)) -> Dict[str, str]:
        """Register this phone for push notifications (call again whenever FCM gives a new token)."""
        case_store(app).add_device(device.token, user.uid, device.platform)
        return {"status": "registered"}

    @app.delete("/me/devices/{token}")
    def remove_device(token: str, user: User = Depends(require_user)) -> Dict[str, str]:
        """Stop pushes to this phone (call on sign-out)."""
        case_store(app).remove_device(token, user.uid)
        return {"status": "removed"}

    def own_case(case_id: str, user: User) -> Dict[str, Any]:
        found = case_store(app).get_case(case_id)
        if found is None or found.get("patient_id") != user.uid:
            raise HTTPException(404, f"no case {case_id}")       # someone else's case looks the same as none
        return found

    @app.get("/me/cases")
    def my_cases(user: User = Depends(require_user)) -> Dict[str, List[Dict[str, Any]]]:
        return {"cases": [patient_view(c) for c in case_store(app).cases_for_patient(user.uid)]}

    @app.get("/me/cases/{case_id}")
    def my_case(case_id: str, user: User = Depends(require_user)) -> Dict[str, Any]:
        return patient_view(own_case(case_id, user))

    @app.post("/me/cases/{case_id}/consent")
    def my_consent(case_id: str, body: TrainingConsent, user: User = Depends(require_user)) -> Dict[str, Any]:
        """Give or withdraw consent for training at any time; every later export follows it."""
        case = own_case(case_id, user)
        case_store(app).set_training_consent(case["case_id"], body.training)
        return patient_view({**case, "consent_training": body.training})

    @app.get("/me/cases/{case_id}/photo")
    def my_photo(case_id: str, user: User = Depends(require_user)) -> Response:
        return photo_response(app, own_case(case_id, user))
