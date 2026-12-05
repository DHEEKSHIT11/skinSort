"""Dermatologist login and sessions for the web review page.

Two ways in, both ending in the same session cookie:
  * Firebase (production): the login page signs in with Firebase and POSTs the ID token to
    /session; only accounts with role=doctor get a session, and the session remembers who it is.
  * DOCTOR_USER / DOCTOR_PASSWORD environment variables: one shared account, for local runs and
    as a fallback when Firebase is not set up. Leave them unset in production.
Doctor-only API routes also accept a Firebase token with role=doctor instead of the cookie.
Sessions live in memory, so a restart signs everyone out.
"""
import hmac
import math
import os
import secrets
import time
from typing import Dict, Optional, Tuple

from fastapi import Cookie, HTTPException, Request

from src.serving.identity import DOCTOR, bearer_token, user_from_token

# Firebase Hosting (skinsortapp.web.app, in front of Cloud Run) drops every cookie except "__session"
COOKIE = "__session"
SESSION_SECONDS = 8 * 60 * 60
_sessions: Dict[str, Tuple[float, str]] = {}      # token -> (time it expires, doctor id)
LOCAL_DOCTOR = "local-doctor"        # the doctor id of the DOCTOR_USER account

# Password guessing: 5 wrong passwords in a row from one address lock it out for 5 minutes.
# Kept in memory like the sessions, so a restart clears it.
MAX_FAILURES = 5
LOCKOUT_SECONDS = 5 * 60
_failures: Dict[str, Tuple[int, float]] = {}   # client address -> (wrong in a row, time of the last)


def lockout_seconds(client: str, now: Optional[float] = None) -> int:
    """Seconds this address must wait before trying again; 0 if it may try now."""
    count, last = _failures.get(client, (0, 0.0))
    if count < MAX_FAILURES:
        return 0
    left = last + LOCKOUT_SECONDS - (time.time() if now is None else now)
    if left <= 0:
        _failures.pop(client, None)     # lock over: a fresh set of tries
        return 0
    return math.ceil(left)


def record_failure(client: str, now: Optional[float] = None) -> None:
    now = time.time() if now is None else now
    count, last = _failures.get(client, (0, 0.0))
    if now - last > LOCKOUT_SECONDS:    # old mistakes do not add up to a lock
        count = 0
    _failures[client] = (count + 1, now)


def record_success(client: str) -> None:
    _failures.pop(client, None)


def credentials_ok(username: str, password: str) -> bool:
    """True only if both env vars are set and both values match (compared in constant time)."""
    want_user = os.environ.get("DOCTOR_USER", "")
    want_pass = os.environ.get("DOCTOR_PASSWORD", "")
    if not want_user or not want_pass:
        return False
    user_ok = hmac.compare_digest(username.encode(), want_user.encode())
    pass_ok = hmac.compare_digest(password.encode(), want_pass.encode())
    return user_ok and pass_ok


def new_session(now: Optional[float] = None, doctor_id: str = LOCAL_DOCTOR) -> str:
    token = secrets.token_urlsafe(32)
    _sessions[token] = ((time.time() if now is None else now) + SESSION_SECONDS, doctor_id)
    return token


def end_session(token: Optional[str]) -> None:
    _sessions.pop(token or "", None)


def session_doctor(token: Optional[str], now: Optional[float] = None) -> Optional[str]:
    """The doctor id of a live session, or None."""
    expires, doctor_id = _sessions.get(token or "", (0.0, ""))
    return doctor_id if (time.time() if now is None else now) < expires else None


def is_valid(token: Optional[str], now: Optional[float] = None) -> bool:
    return session_doctor(token, now) is not None


def require_doctor(request: Request, token: Optional[str] = Cookie(None, alias=COOKIE)) -> str:
    """FastAPI dependency for dermatologist-only routes; returns the doctor's id.

    Accepts the web page's session cookie, or a Firebase token whose account has role=doctor.
    """
    doctor_id = session_doctor(token)
    if doctor_id is not None:
        return doctor_id
    bearer = bearer_token(request)
    if bearer is None:
        raise HTTPException(401, "login required")
    user = user_from_token(request, bearer)
    if user.role != DOCTOR:
        raise HTTPException(403, "this account is not a dermatologist account")
    return user.uid
