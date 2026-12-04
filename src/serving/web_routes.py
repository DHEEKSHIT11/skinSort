"""Serves the simple web pages (plain HTML, no build step) and the dermatologist login."""
import os
from pathlib import Path
from typing import Optional

from fastapi import Cookie, FastAPI, Form, HTTPException
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse, Response

from src.serving import auth

WEB_DIR = Path(__file__).parent / "web"


def add_web_routes(app: FastAPI) -> None:
    @app.get("/", include_in_schema=False)
    def home_page() -> FileResponse:
        return FileResponse(WEB_DIR / "home.html", media_type="text/html")

    @app.get("/assets/skinsort.css", include_in_schema=False)
    def stylesheet() -> FileResponse:
        return FileResponse(WEB_DIR / "skinsort.css", media_type="text/css")

    @app.get("/submit", include_in_schema=False)
    def patient_page() -> FileResponse:
        return FileResponse(WEB_DIR / "patient.html", media_type="text/html")

    @app.get("/login", include_in_schema=False)
    def login_page() -> FileResponse:
        return FileResponse(WEB_DIR / "login.html", media_type="text/html")

    @app.post("/login")
    def login(username: str = Form(""), password: str = Form("")) -> Response:
        if not auth.credentials_ok(username, password):
            raise HTTPException(401, "wrong username or password")
        response = JSONResponse({"status": "ok"})
        response.set_cookie(auth.COOKIE, auth.new_session(), max_age=auth.SESSION_SECONDS,
                            httponly=True, samesite="strict",
                            secure=os.environ.get("COOKIE_SECURE") == "1")
        return response

    @app.post("/logout")
    def logout(token: Optional[str] = Cookie(None, alias=auth.COOKIE)) -> Response:
        auth.end_session(token)
        response = JSONResponse({"status": "logged out"})
        response.delete_cookie(auth.COOKIE)
        return response

    @app.get("/review", include_in_schema=False)
    def review_page(token: Optional[str] = Cookie(None, alias=auth.COOKIE)) -> Response:
        if not auth.is_valid(token):
            return RedirectResponse("/login", status_code=303)
        return FileResponse(WEB_DIR / "review.html", media_type="text/html")
