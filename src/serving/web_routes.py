"""Serves the simple web pages (plain HTML, no build step) and the dermatologist login."""
import html
import json
import os
from pathlib import Path
from typing import Optional

from fastapi import Cookie, FastAPI, Form, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse, Response
from pydantic import BaseModel, Field

from src.serving import auth
from src.serving.identity import DOCTOR, api_key, project_id, user_from_token

WEB_DIR = Path(__file__).parent / "web"
DEFAULT_CLINIC = "Demo Dermatology Clinic"     # made up on purpose: set CLINIC_NAME for a real clinic
ASSETS = {                                     # files served under /assets/, with their types
    "skinsort.css": "text/css",
    "photo-handoff.js": "text/javascript",
    "patient-auth.js": "text/javascript",
    "logo-mark.svg": "image/svg+xml",          # original colours, for light backgrounds
    "logo-mark-dark.svg": "image/svg+xml",     # light camera, for the navy pages
    "favicon.svg": "image/svg+xml",
}


def clinic_name() -> str:
    return os.environ.get("CLINIC_NAME", "").strip() or DEFAULT_CLINIC


def login_config() -> str:
    """What the login page needs to know, as JSON safe to put inside a <script> element.

    With Firebase set up the page signs in with email + password through Firebase; without it, it
    falls back to the DOCTOR_USER / DOCTOR_PASSWORD form. The API key is public by design.
    """
    firebase = {"apiKey": api_key(), "projectId": project_id()} if api_key() and project_id() else None
    return json.dumps({"firebase": firebase}).replace("<", "\\u003c")


class FirebaseSession(BaseModel):
    id_token: str = Field(..., min_length=20, max_length=8192)


def session_response(doctor_id: str) -> JSONResponse:
    response = JSONResponse({"status": "ok"})
    response.set_cookie(auth.COOKIE, auth.new_session(doctor_id=doctor_id), max_age=auth.SESSION_SECONDS,
                        httponly=True, samesite="strict", secure=os.environ.get("COOKIE_SECURE") == "1")
    return response


def add_web_routes(app: FastAPI) -> None:
    @app.get("/", include_in_schema=False)
    def home_page() -> FileResponse:
        return FileResponse(WEB_DIR / "home.html", media_type="text/html")

    @app.get("/assets/{name}", include_in_schema=False)
    def asset(name: str) -> FileResponse:
        # only the files listed in ASSETS; anything else (or a path trick) is a 404
        if name not in ASSETS:
            raise HTTPException(404, "not found")
        return FileResponse(WEB_DIR / name, media_type=ASSETS[name])

    @app.get("/patients", include_in_schema=False)
    def patients_page() -> FileResponse:
        return FileResponse(WEB_DIR / "patients.html", media_type="text/html")

    @app.get("/auth-config.js", include_in_schema=False)
    def auth_config_script() -> Response:
        """Sign-in settings for the patient pages (public: the Firebase web API key is meant to be shared)."""
        return Response(f"window.SKINSORT_AUTH = {login_config()};\n", media_type="text/javascript",
                        headers={"Cache-Control": "no-store"})

    @app.get("/account", include_in_schema=False)
    def account_page() -> FileResponse:
        return FileResponse(WEB_DIR / "account.html", media_type="text/html")

    @app.get("/my-cases", include_in_schema=False)
    def my_cases_page() -> FileResponse:
        return FileResponse(WEB_DIR / "my-cases.html", media_type="text/html")

    @app.get("/submit", include_in_schema=False)
    def patient_page() -> FileResponse:
        return FileResponse(WEB_DIR / "patient.html", media_type="text/html")

    @app.get("/login", include_in_schema=False)
    def login_page() -> HTMLResponse:
        page = (WEB_DIR / "login.html").read_text(encoding="utf-8")
        page = page.replace("__CLINIC_NAME__", html.escape(clinic_name()))
        page = page.replace("__SESSION_HOURS__", str(auth.SESSION_SECONDS // 3600))
        page = page.replace("__LOGIN_CONFIG__", login_config())
        return HTMLResponse(page)

    @app.post("/login")
    def login(request: Request, username: str = Form(""), password: str = Form("")) -> Response:
        # behind a proxy, run uvicorn with --proxy-headers so this is the visitor, not the proxy
        client = request.client.host if request.client else "unknown"
        wait = auth.lockout_seconds(client)
        if wait:
            raise HTTPException(429, "too many wrong passwords; try again later",
                                headers={"Retry-After": str(wait)})
        if not auth.credentials_ok(username, password):
            auth.record_failure(client)
            raise HTTPException(401, "wrong username or password")
        auth.record_success(client)
        return session_response(auth.LOCAL_DOCTOR)

    @app.post("/session")
    def firebase_session(request: Request, body: FirebaseSession) -> Response:
        """Doctor web login with Firebase: the page signs in, sends the ID token, gets the session cookie."""
        user = user_from_token(request, body.id_token)
        if user.role != DOCTOR:
            raise HTTPException(403, "this account is not a dermatologist account")
        return session_response(user.uid)

    @app.post("/logout")
    def logout(token: Optional[str] = Cookie(None, alias=auth.COOKIE)) -> Response:
        auth.end_session(token)
        response = JSONResponse({"status": "logged out"})
        response.delete_cookie(auth.COOKIE)
        return response

    @app.get("/review", include_in_schema=False)
    def review_page(token: Optional[str] = Cookie(None, alias=auth.COOKIE)) -> Response:
        if not auth.is_valid(token):
            # a cookie that no longer works means the session ended (expired, or the server restarted)
            return RedirectResponse("/login?expired=1" if token else "/login", status_code=303)
        return FileResponse(WEB_DIR / "review.html", media_type="text/html")
