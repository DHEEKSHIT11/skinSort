"""Demo data for the local stack: puts a few made-up cases in the local review queue so the
dashboard and alerts have something to show. Local only.

Real cases come through POST /cases, which needs a signed-in patient (Firebase). Without Firebase,
this writes straight into the API's SQLite queue (QUEUE_DB) with the same code the API uses.
Run from the repository root while the stack is up:

    docker compose exec -T api python - < monitoring/demo_cases.py

One case is saved by the fallback (as if the model were down), so SkinSortFallbackScoring fires
for 15 minutes. Decide cases on localhost:8080/review (doctor / demo-pass) to move the decision
count and the override rate.
"""
import io
import os
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

from PIL import Image

from src.queue.ranker import Case
from src.queue.store import CaseStore
from src.serving.answers import case_details
from src.serving.photos import LocalPhotos

# (model tier, P(urgent), who scored it, days since it was sent)
CASES = [("urgent", 0.62, "model", 0.2), ("priority", 0.21, "model", 1.5), ("routine", 0.04, "model", 3.0),
         ("routine", 0.06, "model", 0.5), ("priority", 0.0, "fallback", 0.1)]

store = CaseStore(os.environ.get("QUEUE_DB", "queue.db"))
photos = LocalPhotos(Path(os.environ.get("QUEUE_PHOTOS", "queue_photos")))
now = datetime.now(timezone.utc)
for tier, p_urgent, scored_by, days in CASES:
    case_id = "demo" + uuid.uuid4().hex[:8]
    photo = io.BytesIO()
    Image.new("RGB", (64, 64), (190, 140, 120)).save(photo, "PNG")      # a plain skin-coloured square
    photos.save(f"{case_id}.png", photo.getvalue())
    details = case_details({"q_itch": "3", "q_changed": "yes", "q_bleed": "no"}, "female", "54")
    store.add_case(Case(case_id, tier, p_urgent, now - timedelta(days=days)), scored_by, details, f"{case_id}.png")
    print(f"added {case_id}: {tier} ({scored_by})")
