"""Photo-quality check for the patient upload page: POST /photo-check.

The page calls it as soon as a photo is chosen, so a blurry or dark photo can be retaken
before the case is sent. It returns only plain-language problems, never a score or a tier.
Sending a case (POST /cases) does not depend on it: a patient may still send the photo.
"""
from typing import Any, Dict

from fastapi import FastAPI, File, HTTPException, UploadFile

from src.intake.quality import UnreadablePhoto, check_photo, load_config
from src.serving.queue_routes import MAX_PHOTO_BYTES


def add_intake_routes(app: FastAPI) -> None:

    def config() -> Dict[str, float]:
        if getattr(app.state, "intake_config", None) is None:
            app.state.intake_config = load_config()
        return app.state.intake_config

    @app.post("/photo-check")
    async def photo_check(photo: UploadFile = File(...)) -> Dict[str, Any]:
        data = await photo.read()
        if len(data) > MAX_PHOTO_BYTES:
            raise HTTPException(413, "photo is too large (limit 10 MB)")
        try:
            return check_photo(data, config())
        except UnreadablePhoto:
            raise HTTPException(400, "could not read the photo") from None
