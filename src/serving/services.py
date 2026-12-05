"""Which case store, photo storage, push sender and email sender the API uses.

Chosen from the environment, so the same image runs locally and in the cloud:

    CASE_STORE=firestore   Firestore in FIREBASE_PROJECT_ID   (default: SQLite file QUEUE_DB, "queue.db")
    PHOTO_BUCKET=<name>    private Cloud Storage bucket       (default: folder QUEUE_PHOTOS, "queue_photos")
    PUSH=fcm               real push notifications            (default: only logged)
    FIREBASE_API_KEY       real verification emails           (default: only logged)

Tests replace any of them by setting app.state.queue_store / photo_store / push / email.
"""
import os
from pathlib import Path

from fastapi import FastAPI

from src.serving.identity import api_key, project_id
from src.serving.notify import FcmPush, FirebaseEmail, LogEmail, LogPush
from src.serving.photos import BucketPhotos, LocalPhotos


def case_store(app: FastAPI):
    if getattr(app.state, "queue_store", None) is None:
        if os.environ.get("CASE_STORE", "").lower() == "firestore":
            from src.queue.firestore_store import FirestoreCaseStore
            app.state.queue_store = FirestoreCaseStore(project=project_id())
        else:
            from src.queue.store import CaseStore
            app.state.queue_store = CaseStore(os.environ.get("QUEUE_DB", "queue.db"))
    return app.state.queue_store


def photo_store(app: FastAPI):
    if getattr(app.state, "photo_store", None) is not None:
        return app.state.photo_store
    bucket = os.environ.get("PHOTO_BUCKET", "").strip()
    if bucket:
        app.state.photo_store = BucketPhotos(bucket.removeprefix("gs://"))
        return app.state.photo_store
    return LocalPhotos(Path(os.environ.get("QUEUE_PHOTOS", "queue_photos")))   # read each time: tests move it


def push_sender(app: FastAPI):
    if getattr(app.state, "push", None) is None:
        app.state.push = FcmPush() if os.environ.get("PUSH", "").lower() == "fcm" and project_id() else LogPush()
    return app.state.push


def email_sender(app: FastAPI):
    if getattr(app.state, "email", None) is None:
        key = api_key()
        app.state.email = FirebaseEmail(key) if key else LogEmail()
    return app.state.email
