"""Photo storage (local / bucket), push and email senders, and the make-doctor admin command."""
import sys
import types
from types import SimpleNamespace

import pytest
from google.api_core.exceptions import NotFound

from src.queue.store import CaseStore
from src.serving import admin
from src.serving.notify import FcmPush, FirebaseEmail, LogPush, notify_patient
from src.serving.photos import BucketPhotos, LocalPhotos, media_type


# ---- photos ----

class FakeBucket:
    """Just enough of a google.cloud.storage Bucket."""

    def __init__(self):
        self.files = {}

    def blob(self, name):
        bucket = self

        class Blob:
            def upload_from_string(self, data, content_type):
                bucket.files[name] = (data, content_type)

            def download_as_bytes(self):
                if name not in bucket.files:
                    raise NotFound(name)
                return bucket.files[name][0]

            def delete(self):
                if name not in bucket.files:
                    raise NotFound(name)
                del bucket.files[name]
        return Blob()


@pytest.mark.parametrize("make", [lambda tmp: LocalPhotos(tmp / "photos"),
                                  lambda tmp: BucketPhotos(bucket=FakeBucket())], ids=["local", "bucket"])
def test_photo_stores_save_load_delete(tmp_path, make):
    photos = make(tmp_path)
    assert photos.load("a.jpg") is None
    photos.save("a.jpg", b"jpeg bytes")
    assert photos.load("a.jpg") == b"jpeg bytes"
    photos.delete("a.jpg")
    photos.delete("a.jpg")                     # deleting twice is fine
    assert photos.load("a.jpg") is None


def test_bucket_photos_live_under_a_prefix_with_the_right_type():
    bucket = FakeBucket()
    BucketPhotos(bucket=bucket).save("c1.png", b"png")
    assert bucket.files == {"case-photos/c1.png": (b"png", "image/png")}
    assert media_type("x.JPG") == "image/jpeg" and media_type("x.gif") == "application/octet-stream"


# ---- push ----

def test_notify_patient_does_nothing_for_anonymous_cases_or_patients_without_phones():
    store, push = CaseStore(), LogPush()
    notify_patient(store, push, None, "case_received", "c1")
    notify_patient(store, push, "pat-1", "case_received", "c1")
    assert push.sent == []


def test_fcm_push_sends_generic_text_and_reports_dead_tokens(monkeypatch):
    from firebase_admin import messaging
    sent = {}

    def fake_send(message, app=None):
        sent["message"] = message
        dead = messaging.UnregisteredError("gone")
        return SimpleNamespace(success_count=1, failure_count=1, responses=[
            SimpleNamespace(success=True, exception=None), SimpleNamespace(success=False, exception=dead)])

    monkeypatch.setattr(messaging, "send_each_for_multicast", fake_send)
    monkeypatch.setattr("src.serving.identity.firebase_app", lambda: None)
    dead = FcmPush().send(["good", "gone"], "case_reviewed", {"case_id": "c1"})
    assert dead == ["gone"]
    message = sent["message"]
    assert message.tokens == ["good", "gone"] and message.data == {"event": "case_reviewed", "case_id": "c1"}
    text = (message.notification.title + message.notification.body).lower()
    assert "urgent" not in text and "tier" not in text and "routine" not in text      # nothing on the lock screen


# ---- email ----

def test_firebase_email_asks_firebase_to_send_the_verification(monkeypatch):
    calls = []
    fake_httpx = types.ModuleType("httpx")
    fake_httpx.post = lambda url, params, json, timeout: calls.append((url, params, json)) or SimpleNamespace(
        status_code=200, text="{}")
    monkeypatch.setitem(sys.modules, "httpx", fake_httpx)
    FirebaseEmail("public-key").send_verification("id-token", "pat@example.com")
    assert calls == [("https://identitytoolkit.googleapis.com/v1/accounts:sendOobCode", {"key": "public-key"},
                      {"requestType": "VERIFY_EMAIL", "idToken": "id-token"})]


# ---- admin ----

class FakeAuth:
    def __init__(self):
        self.claims = {"uid-1": {"plan": "pilot"}}

    def get_user_by_email(self, email):
        return SimpleNamespace(uid="uid-1", email=email, email_verified=True, disabled=False,
                               custom_claims=self.claims.get("uid-1"))

    def set_custom_user_claims(self, uid, claims):
        self.claims[uid] = claims


def test_make_and_remove_doctor_keep_other_claims(capsys):
    fake = FakeAuth()
    assert admin.main(["make-doctor", "doc@example.com"], auth=fake) == 0
    assert fake.claims["uid-1"] == {"plan": "pilot", "role": "doctor"}
    assert "sign in again" in capsys.readouterr().out
    admin.main(["show", "doc@example.com"], auth=fake)
    assert "'role': 'doctor'" in capsys.readouterr().out
    admin.main(["remove-doctor", "doc@example.com"], auth=fake)
    assert fake.claims["uid-1"] == {"plan": "pilot"}
