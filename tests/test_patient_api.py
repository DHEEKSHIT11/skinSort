"""Signed-in patients and doctors (Firebase tokens), with a fake token checker.

Covers: who the token says you are, linking cases to patients, the patient's own view of their
cases (never a tier or score), push notifications on received / reviewed, the verification email,
doctors via token, and the doctor web login through /session.
"""
import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from src.queue.store import CaseStore
from src.serving import auth
from src.serving.identity import SignInUnavailable
from src.serving.notify import LogEmail, LogPush
from src.serving.patient_routes import add_patient_routes
from src.serving.queue_routes import add_queue_routes
from src.serving.web_routes import add_web_routes
from tests.test_queue_api import PHOTO, ROUTINE, URGENT

PATIENT = "patient-token-0000000000"
OTHER_PATIENT = "patient-token-1111111111"
DOCTOR = "doctor-token-22222222222"
CLAIMS = {
    PATIENT: {"uid": "pat-1", "email": "pat@example.com", "email_verified": False},
    OTHER_PATIENT: {"uid": "pat-2", "email": "other@example.com", "email_verified": True},
    DOCTOR: {"uid": "doc-1", "email": "doc@example.com", "email_verified": True, "role": "doctor"},
}
PHONE = "fcm-token-for-pat-1-phone-aaaaaaaaaaaaaaaa"


def fake_verify(token):
    if token == "google-is-down-token-000":
        raise SignInUnavailable("certificates")
    if token not in CLAIMS:
        raise ValueError("not a valid token")
    return CLAIMS[token]


def bearer(token):
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture
def api():
    """An app with the queue, patient and web routes; fake sign-in, in-memory store, recorded pushes."""
    results = [URGENT, ROUTINE, URGENT, ROUTINE]

    async def fake_score(**kwargs):
        result = results.pop(0)
        if isinstance(result, Exception):
            raise result
        return result

    app = FastAPI()
    app.state.token_verifier = fake_verify
    app.state.queue_store = CaseStore()
    app.state.push = LogPush()
    app.state.email = LogEmail()
    add_queue_routes(app, fake_score)
    add_patient_routes(app)
    add_web_routes(app)
    return app


def client(app):
    return TestClient(app, follow_redirects=False)


# ---- who you are ----

def test_patient_routes_need_a_valid_sign_in(api):
    c = client(api)
    assert c.get("/me").status_code == 401
    assert c.get("/me", headers=bearer("made-up-token-000000000")).status_code == 401
    assert c.get("/me", headers={"Authorization": "Basic abc"}).status_code == 401
    assert c.get("/me", headers=bearer("google-is-down-token-000")).status_code == 503


def test_without_firebase_set_up_sign_in_is_unavailable(monkeypatch):
    monkeypatch.delenv("FIREBASE_PROJECT_ID", raising=False)
    app = FastAPI()
    app.state.queue_store = CaseStore()
    add_patient_routes(app)
    assert TestClient(app).get("/me", headers=bearer(PATIENT)).status_code == 503


def test_registration_creates_the_account_and_sends_the_welcome_email_once(api):
    c = client(api)
    first = c.post("/me", headers=bearer(PATIENT), json={"name": "Asha"})
    assert first.status_code == 200
    assert first.json() | {"created_at": None} == {
        "uid": "pat-1", "role": "patient", "email": "pat@example.com", "email_verified": False,
        "name": "Asha", "registered": True, "created": True, "created_at": None}
    again = c.post("/me", headers=bearer(PATIENT))                       # no body: keeps the name
    assert again.json()["created"] is False and again.json()["name"] == "Asha"
    assert api.state.email.sent == ["pat@example.com"]                    # only the first time
    c.post("/me", headers=bearer(OTHER_PATIENT))
    assert api.state.email.sent == ["pat@example.com"]                    # already verified: no email


def test_me_before_registering_says_so(api):
    body = client(api).get("/me", headers=bearer(PATIENT)).json()
    assert body["registered"] is False and body["uid"] == "pat-1" and body["role"] == "patient"


def test_doctor_role_comes_only_from_the_token(api):
    assert client(api).get("/me", headers=bearer(DOCTOR)).json()["role"] == "doctor"


# ---- cases ----

def test_a_signed_in_case_belongs_to_the_patient_and_gets_a_push(api):
    c = client(api)
    c.post("/me/devices", headers=bearer(PATIENT), json={"token": PHONE, "platform": "ios"})
    r = c.post("/cases", files=PHOTO, data={"q_itch": "6", "q_grew": "yes"}, headers=bearer(PATIENT))
    assert r.status_code == 201 and set(r.json()) == {"case_id", "status"}
    case_id = r.json()["case_id"]
    assert api.state.queue_store.get_case(case_id)["patient_id"] == "pat-1"
    assert api.state.push.sent == [{"tokens": [PHONE], "event": "case_received", "data": {"case_id": case_id}}]


def test_a_case_without_sign_in_is_refused_and_nothing_is_saved(api, tmp_path):
    r = client(api).post("/cases", files=PHOTO, data={"q_itch": "5"})
    assert r.status_code == 401
    assert api.state.queue_store.open_cases() == [] and api.state.push.sent == []
    assert not (tmp_path / "queue_photos").exists()


def test_a_bad_token_on_a_case_is_refused_not_treated_as_anonymous(api):
    assert client(api).post("/cases", files=PHOTO, headers=bearer("made-up-token-000000000")).status_code == 401
    assert api.state.queue_store.open_cases() == []


def test_patients_see_only_their_own_cases_and_only_the_status(api):
    c = client(api)
    mine = c.post("/cases", files=PHOTO, data={"q_hurt": "3"}, headers=bearer(PATIENT)).json()["case_id"]
    theirs = c.post("/cases", files=PHOTO, headers=bearer(OTHER_PATIENT)).json()["case_id"]
    listed = c.get("/me/cases", headers=bearer(PATIENT)).json()["cases"]
    assert [x["case_id"] for x in listed] == [mine]
    assert set(listed[0]) == {"case_id", "submitted_at", "status", "reviewed_at", "answers", "photo_url",
                              "consent_training"}
    assert listed[0]["status"] == "waiting" and listed[0]["answers"] == {"q_hurt": "3"}
    assert c.get(f"/me/cases/{theirs}", headers=bearer(PATIENT)).status_code == 404
    assert c.get(f"/me/cases/{theirs}/photo", headers=bearer(PATIENT)).status_code == 404
    photo = c.get(f"/me/cases/{mine}/photo", headers=bearer(PATIENT))
    assert photo.status_code == 200 and photo.content == PHOTO["photo"][1]
    assert photo.headers["content-type"] == "image/jpeg"


def test_a_doctor_token_works_on_the_queue_and_the_decision_records_who_decided(api):
    c = client(api)
    c.post("/me/devices", headers=bearer(PATIENT), json={"token": PHONE})
    case_id = c.post("/cases", files=PHOTO, headers=bearer(PATIENT)).json()["case_id"]
    assert c.get("/queue", headers=bearer(PATIENT)).status_code == 403    # patients are not doctors
    assert c.get("/queue", headers=bearer(DOCTOR)).json()["open_cases"] == 1
    r = c.post(f"/cases/{case_id}/decision", json={"final_tier": "urgent"}, headers=bearer(DOCTOR))
    assert r.status_code == 200 and r.json()["agreed"] is True
    assert api.state.queue_store.decisions()[0]["doctor_id"] == "doc-1"
    assert [p["event"] for p in api.state.push.sent] == ["case_received", "case_reviewed"]
    status = c.get(f"/me/cases/{case_id}", headers=bearer(PATIENT)).json()
    assert status["status"] == "reviewed" and status["reviewed_at"] is not None
    assert "tier" not in status and "final_tier" not in str(status)


def test_signed_out_phones_get_no_more_pushes(api):
    c = client(api)
    c.post("/me/devices", headers=bearer(PATIENT), json={"token": PHONE})
    assert c.delete(f"/me/devices/{PHONE}", headers=bearer(OTHER_PATIENT)).status_code == 200   # not theirs
    assert api.state.queue_store.device_tokens("pat-1") == [PHONE]
    c.delete(f"/me/devices/{PHONE}", headers=bearer(PATIENT))
    c.post("/cases", files=PHOTO, headers=bearer(PATIENT))
    assert api.state.push.sent == []


def test_dead_phone_tokens_are_forgotten(api):
    class DeadPhones(LogPush):
        def send(self, tokens, event, data):
            super().send(tokens, event, data)
            return list(tokens)

    api.state.push = DeadPhones()
    c = client(api)
    c.post("/me/devices", headers=bearer(PATIENT), json={"token": PHONE})
    c.post("/cases", files=PHOTO, headers=bearer(PATIENT))
    assert api.state.queue_store.device_tokens("pat-1") == []


def test_a_failing_push_never_loses_the_case(api):
    class Broken(LogPush):
        def send(self, tokens, event, data):
            raise RuntimeError("FCM is down")

    api.state.push = Broken()
    c = client(api)
    c.post("/me/devices", headers=bearer(PATIENT), json={"token": PHONE})
    r = c.post("/cases", files=PHOTO, headers=bearer(PATIENT))
    assert r.status_code == 201 and api.state.queue_store.get_case(r.json()["case_id"]) is not None


def test_answers_are_checked_even_when_the_model_is_down(api):
    async def model_down(**kwargs):
        raise HTTPException(503, "no model")

    app = FastAPI()
    app.state.queue_store = CaseStore()
    app.state.token_verifier = fake_verify
    add_queue_routes(app, model_down)
    c = TestClient(app)
    assert c.post("/cases", files=PHOTO, data={"q_itch": "11"}, headers=bearer(PATIENT)).status_code == 422
    assert c.post("/cases", files=PHOTO, data={"q_itch": "9", "q_bleed": "yes"}, headers=bearer(PATIENT)).status_code == 201


# ---- doctor web login through Firebase ----

def test_firebase_doctor_login_gives_a_session_that_remembers_the_doctor(api):
    c = client(api)
    assert c.post("/session", json={"id_token": PATIENT}).status_code == 403
    assert c.post("/session", json={"id_token": "made-up-token-000000000"}).status_code == 401
    r = c.post("/session", json={"id_token": DOCTOR})
    assert r.status_code == 200
    assert auth.session_doctor(c.cookies.get(auth.COOKIE)) == "doc-1"
    assert c.get("/queue").status_code == 200


def test_login_page_uses_firebase_only_when_it_is_set_up(api, monkeypatch):
    monkeypatch.delenv("FIREBASE_API_KEY", raising=False)
    assert '{"firebase": null}' in client(api).get("/login").text
    monkeypatch.setenv("FIREBASE_API_KEY", "AIza-public-key")
    monkeypatch.setenv("FIREBASE_PROJECT_ID", "skinsort-test")
    page = client(api).get("/login").text
    assert '"apiKey": "AIza-public-key"' in page and "/session" in page


# ---- consent to use a case for training (opt-in, withdrawable) ----

def test_training_consent_is_off_unless_the_patient_ticks_the_box(api):
    c = client(api)
    unticked = c.post("/cases", files=PHOTO, headers=bearer(PATIENT)).json()["case_id"]
    other_text = c.post("/cases", files=PHOTO, data={"consent_training": "maybe"}, headers=bearer(PATIENT)).json()["case_id"]
    ticked = c.post("/cases", files=PHOTO, data={"consent_training": "yes"}, headers=bearer(PATIENT)).json()["case_id"]
    store = api.state.queue_store
    assert [store.get_case(x)["consent_training"] for x in (unticked, other_text, ticked)] == [False, False, True]
    assert c.get(f"/me/cases/{ticked}", headers=bearer(PATIENT)).json()["consent_training"] is True


def test_a_patient_can_withdraw_and_give_consent_again_but_only_for_their_own_cases(api):
    c = client(api)
    case_id = c.post("/cases", files=PHOTO, data={"consent_training": "yes"}, headers=bearer(PATIENT)).json()["case_id"]
    r = c.post(f"/me/cases/{case_id}/consent", json={"training": False}, headers=bearer(PATIENT))
    assert r.status_code == 200 and r.json()["consent_training"] is False
    assert api.state.queue_store.get_case(case_id)["consent_training"] is False
    assert c.post(f"/me/cases/{case_id}/consent", json={"training": True}, headers=bearer(OTHER_PATIENT)).status_code == 404
    assert c.post(f"/me/cases/{case_id}/consent", json={"training": True}).status_code == 401
    assert c.post(f"/me/cases/{case_id}/consent", json={"training": "perhaps"}, headers=bearer(PATIENT)).status_code == 422
    assert api.state.queue_store.get_case(case_id)["consent_training"] is False
