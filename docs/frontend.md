# Changing the web pages

The website is plain HTML, CSS and JavaScript with no build step. Every file is in
`src/serving/web/` and the FastAPI server serves it (`src/serving/web_routes.py`). This note is
for anyone changing the design. It covers what's safe to change and what the page scripts and
server depend on. The API the pages call is in [api.md](api.md).

## Run it locally

```bash
git pull origin main
.venv-model/bin/pip install -r requirements-model.txt
DOCTOR_USER=doctor DOCTOR_PASSWORD=demo-pass .venv-model/bin/uvicorn src.serving.app:app --port 8765
```

Open http://127.0.0.1:8765. Edits to HTML, CSS or JS show up on refresh, with no restart needed.

- **Without Firebase settings:** everything works, but the patient "Sign in" links are hidden and the doctor login uses `doctor` / `demo-pass`.
- **To see patient accounts too:** add `FIREBASE_PROJECT_ID=skinsort-512623 FIREBASE_API_KEY=<key from the team chat>`. The key is public by design, but keep it out of git.

## Pages

| URL | File | Who it's for |
|---|---|---|
| `/` | `home.html` | Choose patient or dermatologist |
| `/patients` | `patients.html` | Patient landing page and quick photo check |
| `/submit` | `patient.html` | Send a photo and answers |
| `/account` | `account.html` | Patient sign in / create account |
| `/my-cases` | `my-cases.html` | A signed-in patient's cases |
| `/login` | `login.html` | Dermatologist sign in |
| `/review` | `review.html` | Dermatologist review queue (needs sign-in) |

These files are shared by every page:
- `skinsort.css`: the stylesheet.
- `patient-auth.js`: patient sign-in.
- `photo-handoff.js`: carries a checked photo from `/patients` to `/submit`.
- `logo-mark-dark.svg`, `logo-mark.svg`, `favicon.svg`: the logo.

## Safe to change freely

- **Colours, fonts, spacing, borders, shadows.** The colours are the variables at the top of `skinsort.css` (`--bg`, `--surface`, `--accent`, `--primary`, …); changing one changes every page. Keep text readable: normal text needs a contrast ratio of at least 4.5:1 against its background.
- **Wording, layout, images, new sections.**
- **New pages:** add a route in `web_routes.py`, following `/account`.

## Don't rename or remove these

**Element `id`s used by the page scripts.** If one is renamed, that feature silently stops working:

| Page | `id`s |
|---|---|
| `patient.html` | `form`, `photo`, `preview`, `preview-img`, `preview-name`, `photo-status`, `override`, `override-box`, `questions`, `review`, `form-status`, `confirm`, `summary`, `send`, `edit`, `send-status`, `done`, `reference`, `tracked`, `done-my-cases`, `account-link`, `account-needed`. Also the small script in `<head>` that sends signed-out visitors to `/account` |
| `patients.html` | `quick-photo`, `quick-pick-label`, `quick-result`, `quick-img`, `quick-status`, `quick-use`, `quick-use-label`, `tips-grid`, `account-link`. Also classes `steps`, `step`, `reveal` and attribute `data-show` |
| `login.html` | `form`, `username-label`, `password`, `show`, `caps`, `submit`, `submit-label`, `message`, `notice`, `model-status`, `model-status-text`, `login-config` |
| `account.html` | `tab-signin`, `tab-signup`, `signin`, `signup`, `signin-email`, `forgot`, `notice`. Also class `auth-submit` and attribute `data-toggle` |
| `my-cases.html` | `list`, `message`, `welcome`, `verify`, `verify-email`, `resend`, `signout`, `who` |
| `review.html` | `list`, `message`, `count`, `updated`, `refresh`, `logout`, `stat-open`, `stat-tiers`, `stat-oldest`, `stat-override`, `stat-fallback`, and for sort / filter `view`, `sort`, `age`, `reset-view`, `view-note`, `view-shown` (keep the option values: the server checks them) |

If you do need to rename one, change it in the `<script>` at the bottom of the same file too.

**Also keep:**
- **Form field names and values.** `q_itch`, `q_grew`, `q_hurt`, `q_changed`, `q_bleed`, `q_elevation`, `sex`, `age`, with answers `yes`, `no` or `0`–`10` (itch and pain). The server checks them and the model reads them.
- **Script tags and their order.** On the patient pages it's `/auth-config.js`, then `/assets/patient-auth.js`, then the page's own script.
- **The placeholders in `login.html`.** `__CLINIC_NAME__`, `__SESSION_HOURS__`, `__LOGIN_CONFIG__`; the server fills these in.
- **The links between pages.** `/patients`, `/submit`, `/account`, `/my-cases`, `/login`, `/review`.
- **No score on patient pages.** Patient pages never show a tier, score or queue position. That's a design decision, and a test checks it.

**New CSS, JS or image files** must be listed in `ASSETS` in `src/serving/web_routes.py`, with their type. Any file not in the list gets a 404 on purpose.

## Before you push

```bash
.venv-model/bin/pytest -q tests
.venv-model/bin/flake8 src tests
```

Some tests in `tests/test_web_pages.py` look for exact text or links on the pages, such as
"Check your answers", "Powered by" and the logo path. If you change that wording on purpose,
update the matching test in the same commit. CI runs the same checks on every pull request.

Then click through the main paths:
1. `/patients`: check a photo, then press "Use this photo".
2. `/submit`: send a case.
3. `/review`: agree with the tier.
4. If Firebase is set: create an account at `/account` and see the case in `/my-cases`.
5. Check a phone-sized window too.
