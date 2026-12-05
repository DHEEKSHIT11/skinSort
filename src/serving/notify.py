"""Messages to patients: push notifications about their case, and the welcome / verification email.

Push goes through Firebase Cloud Messaging (FCM) to every phone the patient registered with
POST /me/devices. The text is deliberately generic: it shows on lock screens, so it never says
what the dermatologist decided or how urgent the case looked.

Settings (environment):
    PUSH=fcm            send real pushes (needs FIREBASE_PROJECT_ID); anything else only logs them
    FIREBASE_API_KEY    lets the server ask Firebase to send the verification email on registration
"""
import logging
from typing import Dict, List, Optional, Sequence, Tuple

log = logging.getLogger("skinsort.notify")

MESSAGES: Dict[str, Tuple[str, str]] = {
    "case_received": ("We received your photo",
                      "A dermatologist will review it. We will let you know when they have."),
    "case_reviewed": ("A dermatologist has reviewed your case",
                      "Open SkinSort to see what happens next."),
}
VERIFY_URL = "https://identitytoolkit.googleapis.com/v1/accounts:sendOobCode"


class LogPush:
    """Records pushes instead of sending them (local runs and tests)."""

    def __init__(self):
        self.sent: List[Dict[str, object]] = []

    def send(self, tokens: Sequence[str], event: str, data: Dict[str, str]) -> List[str]:
        self.sent.append({"tokens": list(tokens), "event": event, "data": dict(data)})
        log.info("push %s to %d phone(s) (not sent: PUSH is not fcm)", event, len(tokens))
        return []


class FcmPush:
    """Real pushes. Returns the tokens FCM says are dead, so they can be forgotten."""

    def send(self, tokens: Sequence[str], event: str, data: Dict[str, str]) -> List[str]:
        from firebase_admin import messaging

        from src.serving.identity import firebase_app
        title, body = MESSAGES[event]
        message = messaging.MulticastMessage(
            tokens=list(tokens), data={"event": event, **data},
            notification=messaging.Notification(title=title, body=body),
            android=messaging.AndroidConfig(priority="high"),
            apns=messaging.APNSConfig(payload=messaging.APNSPayload(aps=messaging.Aps(sound="default"))))
        response = messaging.send_each_for_multicast(message, app=firebase_app())
        gone = (messaging.UnregisteredError, messaging.SenderIdMismatchError)    # app removed / other project
        dead = [t for t, r in zip(tokens, response.responses) if not r.success and isinstance(r.exception, gone)]
        log.info("push %s: %d sent, %d failed, %d dead tokens", event, response.success_count,
                 response.failure_count, len(dead))
        return dead


class LogEmail:
    """Records verification-email requests instead of sending them."""

    def __init__(self):
        self.sent: List[str] = []

    def send_verification(self, id_token: str, email: Optional[str]) -> None:
        self.sent.append(email or "")
        log.info("verification email for %s (not sent: FIREBASE_API_KEY not set)", email)


class FirebaseEmail:
    """Asks Firebase Auth to send its verification email (the template is edited in the Firebase console)."""

    def __init__(self, api_key: str):
        self.api_key = api_key

    def send_verification(self, id_token: str, email: Optional[str]) -> None:
        import httpx
        r = httpx.post(VERIFY_URL, params={"key": self.api_key},
                       json={"requestType": "VERIFY_EMAIL", "idToken": id_token}, timeout=10)
        if r.status_code != 200:
            log.warning("verification email for %s failed: %s %s", email, r.status_code, r.text[:200])


def notify_patient(store, push, patient_id: Optional[str], event: str, case_id: str) -> None:
    """Push `event` to every phone of this patient; forget tokens FCM reports as dead. Never raises:
    it runs after the response was sent, and a failed push must not lose the case."""
    if not patient_id:
        return
    try:
        tokens = store.device_tokens(patient_id)
        if not tokens:
            log.info("push %s: patient has no registered phone", event)
            return
        for dead in push.send(tokens, event, {"case_id": case_id}):
            store.remove_device(dead)
    except Exception:
        log.exception("push %s for case %s failed", event, case_id)


def send_verification(email_sender, id_token: str, email: Optional[str]) -> None:
    try:
        email_sender.send_verification(id_token, email)
    except Exception:
        log.exception("verification email for %s failed", email)
