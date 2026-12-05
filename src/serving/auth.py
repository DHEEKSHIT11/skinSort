"""Dermatologist login: one account from environment variables, sessions kept in memory."""
import hmac
import math
import os
import secrets
import time
from typing import Dict, Optional, Tuple

from fastapi import Cookie, HTTPException

COOKIE = "skinsort_session"
SESSION_SECONDS = 8 * 60 * 60
_sessions: Dict[str, float] = {}      # token -> time it expires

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


def new_session(now: Optional[float] = None) -> str:
    token = secrets.token_urlsafe(32)
    _sessions[token] = (time.time() if now is None else now) + SESSION_SECONDS
    return token


def end_session(token: Optional[str]) -> None:
    _sessions.pop(token or "", None)


def is_valid(token: Optional[str], now: Optional[float] = None) -> bool:
    expires = _sessions.get(token or "")
    return expires is not None and (time.time() if now is None else now) < expires


def require_doctor(token: Optional[str] = Cookie(None, alias=COOKIE)) -> None:
    """FastAPI dependency: add it to a route to make it dermatologist-only."""
    if not is_valid(token):
        raise HTTPException(401, "login required")
