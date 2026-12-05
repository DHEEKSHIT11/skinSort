"""Smoke test for a deployed SkinSort server. The CD pipeline runs it on a new Cloud Run revision
before any visitor is sent to it, and again on the public address after the switch.

    python -m src.serving.smoke https://candidate---skinsort-....run.app

Checks: the model loads and scores a photo, every page loads, the photo check works, sign-in is
on, sending a case needs an account, the doctor page and the shared demo login are closed.
Exit code 1 if anything fails. Only the standard library and Pillow, so it runs anywhere.
"""
import argparse
import io
import json
import sys
import time
import urllib.error
import urllib.request
import uuid
from typing import Callable, Dict, List, Optional, Tuple

from PIL import Image, ImageDraw

Reply = Tuple[int, Dict[str, str], bytes]
Fetch = Callable[[str, str, Optional[bytes], Dict[str, str]], Reply]

PAGES = ["/", "/patients", "/account", "/login", "/submit", "/my-cases", "/assets/skinsort.css"]
TIERS = {"urgent", "priority", "routine"}


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None                                   # report the 303 itself, do not follow it


def http_fetch(base: str, timeout: float = 90) -> Fetch:
    opener = urllib.request.build_opener(_NoRedirect)

    def fetch(method: str, path: str, body: Optional[bytes] = None, headers: Optional[Dict[str, str]] = None) -> Reply:
        request = urllib.request.Request(base.rstrip("/") + path, data=body, method=method, headers=headers or {})
        try:
            with opener.open(request, timeout=timeout) as r:
                return r.status, {k.lower(): v for k, v in r.headers.items()}, r.read()
        except urllib.error.HTTPError as e:
            return e.code, {k.lower(): v for k, v in e.headers.items()}, e.read()
    return fetch


def sample_photo() -> bytes:
    """A made-up skin-coloured photo with a darker spot: enough for the model to score."""
    image = Image.new("RGB", (320, 320), (196, 150, 128))
    ImageDraw.Draw(image).ellipse((110, 115, 210, 205), fill=(112, 72, 60))
    out = io.BytesIO()
    image.save(out, "JPEG", quality=90)
    return out.getvalue()


def multipart(fields: Dict[str, str], photo: bytes) -> Tuple[bytes, Dict[str, str]]:
    boundary = uuid.uuid4().hex
    parts = [f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode()
             for k, v in fields.items()]
    parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="photo"; filename="smoke.jpg"\r\n'
                 f'Content-Type: image/jpeg\r\n\r\n'.encode() + photo + b"\r\n")
    return b"".join(parts) + f"--{boundary}--\r\n".encode(), {"Content-Type": f"multipart/form-data; boundary={boundary}"}


def wait_for_model(fetch: Fetch, wait_seconds: float, pause: float = 10) -> Tuple[bool, str]:
    """A new revision may take ~40 s to start and load the model."""
    deadline, last = time.monotonic() + wait_seconds, "no answer"
    while True:
        try:
            status, _, body = fetch("GET", "/health", None, {})
            if status == 200 and json.loads(body).get("model_loaded"):
                return True, "model loaded"
            last = f"HTTP {status}: {body[:120]!r}"
        except Exception as exc:                      # not started yet
            last = str(exc)
        if time.monotonic() >= deadline:
            return False, last
        time.sleep(pause)


def run(fetch: Fetch, wait_seconds: float = 300, pause: float = 10) -> List[str]:
    """Returns the failed checks (empty = all good) and prints one line per check."""
    failed: List[str] = []

    def check(ok: bool, label: str) -> None:
        print(("PASS " if ok else "FAIL ") + label, flush=True)
        if not ok:
            failed.append(label)

    ok, detail = wait_for_model(fetch, wait_seconds, pause)
    check(ok, f"/health: {detail}")
    if not ok:
        return failed

    for path in PAGES:
        status = fetch("GET", path, None, {})[0]
        check(status == 200, f"GET {path}: {status}")
    status, _, body = fetch("GET", "/auth-config.js", None, {})
    check(status == 200 and b'"apiKey"' in body, "patient sign-in (Firebase) is switched on")
    status, headers, _ = fetch("GET", "/review", None, {})
    check(status == 303 and headers.get("location", "").startswith("/login"), f"doctor page needs a login: {status}")
    form = b"username=doctor&password=demo-pass"
    status, headers, _ = fetch("POST", "/login", form, {"Content-Type": "application/x-www-form-urlencoded"})
    check(status in (401, 429) and "set-cookie" not in headers, f"the shared demo doctor login is off: {status}")

    photo = sample_photo()
    body, headers = multipart({"q_itch": "4"}, photo)
    status = fetch("POST", "/cases", body, headers)[0]
    check(status == 401, f"sending a case without an account is refused: {status}")
    body, headers = multipart({}, photo)
    status, _, reply = fetch("POST", "/photo-check", body, headers)
    check(status == 200 and "ok" in json.loads(reply or b"{}"), f"photo check: {status}")
    body, headers = multipart({"q_itch": "6", "q_grew": "yes", "sex": "female", "age": "60"}, photo)
    status, _, reply = fetch("POST", "/triage", body, headers)
    scored = json.loads(reply) if status == 200 else {}
    total = sum(scored.get("probabilities", {}).values())
    check(scored.get("triage") in TIERS and abs(total - 1) < 0.01,
          f"the model scores a photo: {status} {scored.get('triage')} (probabilities add up to {total:.3f})")
    return failed


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("url")
    parser.add_argument("--wait", type=float, default=300, help="seconds to wait for the model to load")
    args = parser.parse_args(argv)
    failed = run(http_fetch(args.url), args.wait)
    print("smoke test:", "all passed" if not failed else f"{len(failed)} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
