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


def test_five_wrong_passwords_lock_the_address_for_a_while(monkeypatch):
    monkeypatch.setattr(auth, "_failures", {})
    for i in range(auth.MAX_FAILURES - 1):
        auth.record_failure("1.2.3.4", now=100.0 + i)
    assert auth.lockout_seconds("1.2.3.4", now=105.0) == 0          # 4 wrong: still allowed
    auth.record_failure("1.2.3.4", now=105.0)
    assert auth.lockout_seconds("1.2.3.4", now=106.0) == auth.LOCKOUT_SECONDS - 1
    assert auth.lockout_seconds("5.6.7.8", now=106.0) == 0          # other addresses unaffected
    assert auth.lockout_seconds("1.2.3.4", now=105.0 + auth.LOCKOUT_SECONDS) == 0   # lock over
    assert "1.2.3.4" not in auth._failures                          # and a fresh set of tries


def test_success_or_old_mistakes_reset_the_count(monkeypatch):
    monkeypatch.setattr(auth, "_failures", {})
    for i in range(auth.MAX_FAILURES - 1):
        auth.record_failure("a", now=float(i))
    auth.record_success("a")
    auth.record_failure("a", now=10.0)
    assert auth._failures["a"][0] == 1
    for i in range(auth.MAX_FAILURES - 2):
        auth.record_failure("b", now=float(i))
    auth.record_failure("b", now=1000.0)                            # long after the others
    assert auth._failures["b"][0] == 1
