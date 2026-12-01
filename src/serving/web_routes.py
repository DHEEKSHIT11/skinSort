"""Serves the simple web pages (plain HTML, no build step)."""
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse

WEB_DIR = Path(__file__).parent / "web"


def add_web_routes(app: FastAPI) -> None:
    @app.get("/submit", include_in_schema=False)
    def patient_page() -> FileResponse:
        return FileResponse(WEB_DIR / "patient.html", media_type="text/html")

    @app.get("/review", include_in_schema=False)
    def review_page() -> FileResponse:
        return FileResponse(WEB_DIR / "review.html", media_type="text/html")
