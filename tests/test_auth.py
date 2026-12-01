"""Login logic: credentials from the environment, expiring in-memory sessions."""
from src.serving import auth


def test_no_login_possible_when_env_not_set(monkeypatch):
    monkeypatch.delenv("DOCTOR_USER", raising=False)
    monkeypatch.delenv("DOCTOR_PASSWORD", raising=False)
    assert not auth.credentials_ok("", "")
    assert not auth.credentials_ok("doc", "pw")


def test_only_the_right_user_and_password_work(monkeypatch):
    monkeypatch.setenv("DOCTOR_USER", "doc")
    monkeypatch.setenv("DOCTOR_PASSWORD", "pw")
    assert auth.credentials_ok("doc", "pw")
    assert not auth.credentials_ok("doc", "wrong")
    assert not auth.credentials_ok("other", "pw")


def test_session_is_valid_until_it_ends_or_expires():
    token = auth.new_session(now=1000.0)
    assert auth.is_valid(token, now=1001.0)
    assert not auth.is_valid(token, now=1000.0 + auth.SESSION_SECONDS + 1)
    other = auth.new_session(now=1000.0)
    auth.end_session(other)
    assert not auth.is_valid(other, now=1001.0)


def test_unknown_or_missing_token_is_rejected():
    assert not auth.is_valid("made-up-token")
    assert not auth.is_valid(None)
