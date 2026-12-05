"""Firebase sign-in: check the token a client sends and say who it is (patient or doctor).

Clients (the Flutter app, the doctor web page, curl) sign in with Firebase Authentication and send

    Authorization: Bearer <Firebase ID token>

The server never sees a password; it checks the token's signature, expiry and project with
firebase-admin. Doctors carry the custom claim role=doctor, which only an admin can set
(`python -m src.serving.admin make-doctor EMAIL`); every other account is a patient.

Settings (environment):
    FIREBASE_PROJECT_ID   turns sign-in on; without it, endpoints that need a signed-in user return 503
    FIREBASE_API_KEY      the project's web API key (public); used for the verification email and the
                          doctor web login
"""
import os
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Optional

from fastapi import HTTPException, Request

PATIENT, DOCTOR = "patient", "doctor"
Verifier = Callable[[str], Dict[str, Any]]      # ID token -> its claims; ValueError if not valid


class SignInUnavailable(RuntimeError):
    """The server could not check a token (e.g. Google's signing keys could not be fetched)."""


@dataclass(frozen=True)
class User:
    uid: str
    role: str
    email: Optional[str] = None
    email_verified: bool = False
    token: str = field(default="", repr=False)     # kept only for calls made for this user right now


def project_id() -> Optional[str]:
    return os.environ.get("FIREBASE_PROJECT_ID", "").strip() or None


def api_key() -> Optional[str]:
    return os.environ.get("FIREBASE_API_KEY", "").strip() or None


def firebase_app():
    """The firebase-admin app, created once. Credentials are Application Default Credentials: the
    service's own account on Cloud Run, `gcloud auth application-default login` on a laptop. No key file."""
    import firebase_admin
    try:
        return firebase_admin.get_app()
    except ValueError:
        return firebase_admin.initialize_app(options={"projectId": project_id()})


def firebase_verifier(token: str) -> Dict[str, Any]:
    from firebase_admin import auth
    try:
        return auth.verify_id_token(token, app=firebase_app(), clock_skew_seconds=10)
    except auth.CertificateFetchError as exc:
        raise SignInUnavailable(str(exc)) from exc
    except (auth.InvalidIdTokenError, ValueError) as exc:       # expired, revoked, wrong project, garbage
        raise ValueError(str(exc)) from exc


def verifier(request: Request) -> Optional[Verifier]:
    """Tests put a fake in app.state.token_verifier; otherwise Firebase, if a project is configured."""
    state = request.app.state
    if getattr(state, "token_verifier", None) is None and project_id():
        state.token_verifier = firebase_verifier
    return getattr(state, "token_verifier", None)


def bearer_token(request: Request) -> Optional[str]:
    scheme, _, value = request.headers.get("authorization", "").partition(" ")
    if scheme.lower() != "bearer":
        return None
    return value.strip() or None


def user_from_token(request: Request, token: str) -> User:
    verify = verifier(request)
    if verify is None:
        raise HTTPException(503, "sign-in is not set up on this server")
    try:
        claims = verify(token)
    except ValueError:
        raise HTTPException(401, "your sign-in has expired or is not valid; sign in again",
                            headers={"WWW-Authenticate": "Bearer"}) from None
    except SignInUnavailable:
        raise HTTPException(503, "could not check your sign-in right now; try again shortly") from None
    return User(uid=claims["uid"], role=DOCTOR if claims.get("role") == DOCTOR else PATIENT,
                email=claims.get("email"), email_verified=bool(claims.get("email_verified")), token=token)


def optional_user(request: Request) -> Optional[User]:
    """FastAPI dependency: the signed-in user, or None when there is no Authorization header
    (the web form's anonymous cases). A header with a bad token is a 401, never "anonymous"."""
    token = bearer_token(request)
    return None if token is None else user_from_token(request, token)


def require_user(request: Request) -> User:
    """FastAPI dependency for the patient endpoints: any signed-in account."""
    user = optional_user(request)
    if user is None:
        raise HTTPException(401, "sign in required", headers={"WWW-Authenticate": "Bearer"})
    return user
