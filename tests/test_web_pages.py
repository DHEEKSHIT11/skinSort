"""The web pages and the dermatologist login."""
from fastapi.testclient import TestClient

from src.serving import app as serving
from src.serving import auth


def client():
    return TestClient(serving.app, follow_redirects=False)


def test_home_page_links_to_both_sides():
    r = client().get("/")
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/html")
    assert 'href="/patients"' in r.text and 'href="/submit"' in r.text and 'href="/login"' in r.text
    # the redesigned home page: the four steps and the script that fills the example queue
    assert r.text.count("<li><b>") == 4 and 'id="queue"' in r.text and "getElementById('queue')" in r.text


def test_stylesheet_is_served():
    r = client().get("/assets/skinsort.css")
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/css")


def test_logo_files_are_served_and_other_names_are_not():
    c = client()
    for name in ("logo-mark.svg", "logo-mark-dark.svg", "favicon.svg"):
        r = c.get(f"/assets/{name}")
        assert r.status_code == 200 and r.headers["content-type"].startswith("image/svg+xml")
        assert r.text.startswith("<svg")
    assert c.get("/assets/login.html").status_code == 404       # only listed files
    assert c.get("/assets/..%2Fauth.py").status_code == 404


def test_every_page_shows_the_logo_and_favicon():
    c = client()
    c.cookies.set(auth.COOKIE, auth.new_session())
    for path in ("/", "/patients", "/submit", "/login", "/review"):
        page = c.get(path).text
        assert "/assets/logo-mark-dark.svg" in page and "/assets/favicon.svg" in page, path


def test_photo_handoff_script_is_served():
    r = client().get("/assets/photo-handoff.js")
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/javascript")
    assert "PhotoHandoff" in r.text


def test_patients_landing_page():
    r = client().get("/patients")
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/html")
    assert 'href="/submit"' in r.text and 'id="how"' in r.text
    # the quick check uses the same endpoint as the upload page and hands the photo over
    assert "/photo-check" in r.text and "/assets/photo-handoff.js" in r.text
    assert "p_urgent" not in r.text and "probabilities" not in r.text


def test_patient_page_picks_up_a_checked_photo():
    r = client().get("/submit")
    assert "/assets/photo-handoff.js" in r.text and "PhotoHandoff.take" in r.text


def test_patient_page_is_served():
    r = client().get("/submit")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/html")
    assert "/cases" in r.text and "Send" in r.text
    # photo checked before sending, answers confirmed before sending
    assert "/photo-check" in r.text and "Check your answers" in r.text


def test_patient_page_never_mentions_a_score_field():
    r = client().get("/submit")
    assert "p_urgent" not in r.text and "probabilities" not in r.text


def test_login_page_is_served():
    r = client().get("/login")
    assert r.status_code == 200 and "/login" in r.text
    assert "__" not in r.text                                   # every placeholder was filled in


def test_login_page_names_the_clinic_and_session_length(monkeypatch):
    monkeypatch.delenv("CLINIC_NAME", raising=False)
    r = client().get("/login")
    assert "Demo Dermatology Clinic" in r.text and "Powered by" in r.text
    assert f"up to {auth.SESSION_SECONDS // 3600} hours" in r.text
    monkeypatch.setenv("CLINIC_NAME", "Skin & <Co>")
    assert "Skin &amp; &lt;Co&gt;" in client().get("/login").text   # escaped, never raw HTML


def test_login_page_checks_the_model_and_links_to_patients():
    r = client().get("/login")
    assert 'fetch("/health")' in r.text and 'href="/patients"' in r.text
    assert 'method="post"' in r.text                            # no password in the URL without JS


def test_too_many_wrong_passwords_are_refused_for_a_while(monkeypatch):
    monkeypatch.setattr(auth, "_failures", {})
    monkeypatch.setenv("DOCTOR_USER", "doc")
    monkeypatch.setenv("DOCTOR_PASSWORD", "pw")
    c = client()
    for _ in range(auth.MAX_FAILURES):
        assert c.post("/login", data={"username": "doc", "password": "guess"}).status_code == 401
    locked = c.post("/login", data={"username": "doc", "password": "pw"})   # even the right one
    assert locked.status_code == 429 and 0 < int(locked.headers["retry-after"]) <= auth.LOCKOUT_SECONDS


def test_review_page_sends_visitors_to_login():
    r = client().get("/review")
    assert r.status_code == 303 and r.headers["location"] == "/login"


def test_review_page_explains_an_ended_session():
    c = client()
    c.cookies.set(auth.COOKIE, "session-from-before-a-restart")
    r = c.get("/review")
    assert r.status_code == 303 and r.headers["location"] == "/login?expired=1"


def test_review_page_is_served_to_a_logged_in_doctor():
    c = client()
    c.cookies.set(auth.COOKIE, auth.new_session())
    r = c.get("/review")
    assert r.status_code == 200
    assert "/queue" in r.text and "/decision" in r.text
    assert 'id="sort"' in r.text and 'id="age"' in r.text          # sort and age filter


def test_login_then_logout(monkeypatch):
    monkeypatch.setenv("DOCTOR_USER", "doc")
    monkeypatch.setenv("DOCTOR_PASSWORD", "pw")
    c = client()
    assert c.post("/login", data={"username": "doc", "password": "wrong"}).status_code == 401
    assert c.get("/queue").status_code == 401
    assert c.post("/login", data={"username": "doc", "password": "pw"}).status_code == 200
    assert c.get("/queue").status_code == 200
    assert c.post("/logout").status_code == 200
    assert c.get("/queue").status_code == 401


def test_patient_account_pages_are_served_with_the_sign_in_script():
    c = client()
    for path in ("/account", "/my-cases"):
        page = c.get(path)
        assert page.status_code == 200 and page.headers["content-type"].startswith("text/html")
        assert "/auth-config.js" in page.text and "/assets/patient-auth.js" in page.text, path
    script = c.get("/assets/patient-auth.js")
    assert script.status_code == 200 and "PatientAuth" in script.text and "securetoken.googleapis.com" in script.text


def test_auth_config_script_says_whether_patient_accounts_are_on(monkeypatch):
    monkeypatch.delenv("FIREBASE_API_KEY", raising=False)
    off = client().get("/auth-config.js")
    assert off.headers["content-type"].startswith("text/javascript")
    assert off.text == 'window.SKINSORT_AUTH = {"firebase": null};\n'
    monkeypatch.setenv("FIREBASE_API_KEY", "AIza-public</script>")
    monkeypatch.setenv("FIREBASE_PROJECT_ID", "skinsort-test")
    on = client().get("/auth-config.js").text
    assert '"projectId": "skinsort-test"' in on and "</script>" not in on      # escaped, cannot break a page


def test_upload_and_landing_pages_offer_sign_in_and_my_cases():
    c = client()
    submit = c.get("/submit").text
    assert "/assets/patient-auth.js" in submit and "PatientAuth.api(\"/cases\"" in submit and "/my-cases" in submit
    assert "/assets/patient-auth.js" in c.get("/patients").text and 'href="/account"' in c.get("/").text


def test_sending_a_photo_needs_an_account():
    page = client().get("/submit").text
    # signed-out visitors are sent to sign in before the form is drawn; no "optional" wording anywhere
    assert 'window.location.replace("/account?next=/submit")' in page.split("</head>")[0]
    assert 'id="account-needed"' in page
    for path in ("/", "/patients", "/submit", "/account", "/my-cases"):
        text = client().get(path).text.lower()
        assert "without an account" not in text and "accounts needed" not in text and "no account" not in text, path


def test_training_consent_is_an_unticked_opt_in_sent_with_the_form():
    import re
    page = client().get("/submit").text
    box = re.search(r'<input[^>]*id="consent-training"[^>]*>', page).group(0)
    assert 'type="checkbox"' in box and 'name="consent_training"' in box and 'value="yes"' in box
    assert 'form="form"' in box                  # outside the <form>, still sent by new FormData(form)
    assert "checked" not in box                  # opt-in: never ticked by default
    assert "reviewed the same way either way" in page


def test_my_cases_lets_the_patient_change_their_training_choice():
    page = client().get("/my-cases").text
    assert '"/consent"' in page and "training: !on" in page
    assert "Stop using it" in page and "Allow it" in page
