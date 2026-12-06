# SkinSort API

This is the contract between the SkinSort server and its clients: the Flutter patient app, the
web pages and scripts. The server is FastAPI (`src/serving/`). Every response is JSON unless noted,
and every error is JSON in the form `{"detail": "..."}`.

**Base URL**
- Cloud: `https://skinsortapp.web.app`, which Firebase Hosting forwards to the Cloud Run service `skinsort`
  (us-central1). The direct Cloud Run address `https://skinsort-308908311885.us-central1.run.app`
  works too. Firebase Hosting passes on only one cookie, `__session`, which is why the web
  session cookie has that name.
- Local: `http://localhost:8080` (iOS simulator) or `http://10.0.2.2:8080` (Android emulator).

**Ground rule for every patient screen:** the patient endpoints never give a patient a tier, a
score, a probability or a place in the queue. The app must not try to show one. (`POST /triage`,
section 2, does return a tier and probabilities. It is for testing and the post-deploy smoke test;
no patient screen calls it.)

---

## 1. Signing in (Firebase Authentication)

The Flutter app (`mobile/`) signs users in with Firebase Auth (email and password) through
Firebase's REST API, like the website: `accounts:signUp` / `accounts:signInWithPassword`, and
`securetoken.googleapis.com/v1/token` to refresh. It needs only the project's web API key (no
`firebase_auth` package or native config). It then sends the user's ID token on every request
that needs a signed-in user:

```
Authorization: Bearer <idToken>
```

- The ID token lasts one hour; refresh it with the refresh token before it runs out.
- If a request returns **401**, refresh the token and retry once. If it fails again, sign the user out.
- **503** on a sign-in route means the server can't check sign-ins right now (or isn't set up for them). Show "try again shortly".

**The website does the same.** `/account` (sign in, create account, reset password) and
`/my-cases` use `src/serving/web/patient-auth.js`, which signs in with Firebase's REST API (settings
from `GET /auth-config.js`), keeps the session in the browser and sends the same bearer token. `/submit` needs a signed-in patient: signed-out visitors are sent to
`/account` first, then back to the form.

**Roles**
- Anyone who signs up is a **patient**.
- **Doctors** are created by an admin. They can't sign up in the app; the server only treats an account as a doctor if Firebase says so (see section 6).

### Flows

Push notifications are not switched on in any client yet: neither the Flutter app
(`mobile/README.md`, "Push notifications") nor the website registers a phone. The steps marked
"push" below are for when they are.

**Sign up**
1. `accounts:signUp` with email and password.
2. `POST /me` with `{"name": "..."}`. The server asks Firebase to send the "verify your email" message, which is the registration acknowledgement. **Don't send a verification email yourself on sign-up** (`accounts:sendOobCode`), or the user gets two. A "send it again" button the user taps is fine.
3. Push: get the FCM token, then `POST /me/devices`.

**Sign in**
1. `accounts:signInWithPassword`.
2. `GET /me`. If `registered` is `false`, call `POST /me`.
3. Push: `POST /me/devices` with the current FCM token.

**FCM token refresh** (push)
- Listen to `onTokenRefresh` and call `POST /me/devices` again.

**Sign out**
1. Push: `DELETE /me/devices/{token}`.
2. Forget the stored ID and refresh tokens.

---

## 2. Patient endpoints

| Method and path | Sign-in | What it does |
|---|---|---|
| `GET /health` | none | Server and model status |
| `POST /photo-check` | none | Is the photo clear enough? Nothing is stored |
| `POST /triage` | none | Score a photo without saving anything (tier and probabilities). For tests and the smoke test only; no patient screen uses it |
| `POST /cases` | required | Send a case. It belongs to the patient, who can follow it in My cases (and gets push notifications on registered phones) |
| `POST /me` | required | Create or update the account record (registration) |
| `GET /me` | required | Who am I |
| `POST /me/devices` | required | Register this phone for push notifications |
| `DELETE /me/devices/{token}` | required | Stop push notifications to this phone |
| `GET /me/cases` | required | My cases, newest first |
| `GET /me/cases/{case_id}` | required | One of my cases |
| `GET /me/cases/{case_id}/photo` | required | The photo of one of my cases (image bytes) |
| `POST /me/cases/{case_id}/consent` | required | Allow or stop using one of my cases for training: `{"training": true}` or `{"training": false}` |

### `POST /photo-check`

Multipart form with one field, `photo`. Call it as soon as the user picks a photo.

```json
{"ok": false, "problems": [{"code": "blurry", "message": "The photo looks blurry. Hold the phone still and tap the spot on screen to focus."}]}
```

- Problem codes: `too_small`, `too_dark`, `too_bright`, `low_contrast`, `blurry`.
- Show `message` as written.
- The user may still send the photo anyway.
- Errors: **400** if the file isn't an image, **413** if it's over 10 MB.

### `POST /triage`

The same form fields as `POST /cases` below (without `consent_training`). Nothing is saved and no
sign-in is needed. Response:

```json
{"triage": "urgent", "urgent": true, "probabilities": {"routine": 0.61, "priority": 0.28, "urgent": 0.11},
 "urgent_threshold": 0.0753, "unanswered": ["q_hurt"]}
```

- `urgent_threshold` is the threshold used for this photo (lower for some sex and age groups).
- Errors: **400** if the photo can't be scored, **422** if an answer is out of range, **503** if the
  server has no model.

### `POST /cases`

Multipart form fields:

| Field | Values | Notes |
|---|---|---|
| `photo` | file, required | **JPEG or PNG only, at most 10 MB.** iPhones save HEIC by default: convert to JPEG before upload. Resize so the longest side is about 2000 px, quality about 90. |
| `q_itch` | `"0"` … `"10"`, or empty | How itchy (0 = not at all). Empty means "not sure". |
| `q_hurt` | `"0"` … `"10"`, or empty | How painful |
| `q_grew` | `"yes"`, `"no"`, or empty | Has it grown? |
| `q_changed` | `"yes"`, `"no"`, or empty | Has its colour or shape changed? |
| `q_bleed` | `"yes"`, `"no"`, or empty | Has it bled? |
| `q_elevation` | `"yes"`, `"no"`, or empty | Is it raised above the skin? |
| `sex` | `"female"`, `"male"`, or empty | Optional |
| `age` | `"0"` … `"120"`, or empty | Optional, in years |
| `consent_training` | `"yes"`, or leave it out | Optional opt-in: the patient allows this case to be used to train the model, without name or e-mail. Show it unticked by default. Only `"yes"` (or `"true"`, `"1"`, `"on"`) counts as consent; anything else, or no field, is no |

Response **201**:

```json
{"case_id": "3c147f88fcab", "status": "received"}
```

Errors:

| Code | Meaning |
|---|---|
| 400 | Unreadable photo |
| 401 | Not signed in, or the token has expired. Sending a case needs an account |
| 413 | Photo too large |
| 415 | Photo isn't JPEG or PNG |
| 422 | An answer is out of range; `detail` says which |
| 503 | The server can't check sign-ins right now (or isn't set up for them). Show "try again shortly" |

If the model is down, the case is still saved and queued first come, first served. The patient
sees no difference.

### `POST /me`

The body is optional: `{"name": "Asha"}`. Response:

```json
{"uid": "7Xty...", "role": "patient", "email": "asha@example.com", "email_verified": false,
 "name": "Asha", "registered": true, "created_at": "2026-12-05T10:00:00+00:00", "created": true}
```

- `created` is `true` only the first time.
- `GET /me` returns the same fields without `created`. `registered` is `false` until `POST /me` has been called.

### `POST /me/devices`

Body: `{"token": "<FCM registration token>", "platform": "android" | "ios" | "web"}`. Returns `{"status": "registered"}`.

### `GET /me/cases`

```json
{"cases": [{"case_id": "3c147f88fcab", "submitted_at": "2026-12-05T10:02:11+00:00",
            "status": "waiting", "reviewed_at": null,
            "answers": {"q_itch": "7", "q_grew": "yes", "sex": "female", "age": "34"},
            "photo_url": "/me/cases/3c147f88fcab/photo", "consent_training": false}]}
```

- `status` is `"waiting"` until a dermatologist decides, then `"reviewed"` with `reviewed_at` set.
- `consent_training` is the patient's current choice about training. Change it with
  `POST /me/cases/{case_id}/consent` and body `{"training": true}` or `{"training": false}`. The
  response is the updated case. The patient can change it at any time, and later training exports
  follow the current value.
- `GET /me/cases/{case_id}` returns one of these objects.
- Another patient's case returns **404**, the same as a case that doesn't exist.

---

## 3. Push notifications (FCM)

The server sends a notification to every registered phone of the patient. No client registers a
phone yet (section 1, "Flows"), so today the server only logs these:

| `data.event` | When | Title (body text is just as generic) |
|---|---|---|
| `case_received` | The case was saved | "We received your photo" |
| `case_reviewed` | A dermatologist recorded a decision | "A dermatologist has reviewed your case" |

- `data.case_id` carries the case. When the user taps a notification, open that case's status screen.
- The text never says what was decided, because notifications show on lock screens.
- Pushes to iPhones need the paid Apple Developer Program; Android needs nothing extra.

---

## 4. Dermatologist endpoints (web page, scripts)

Each of these, except the last four rows, accepts the web session cookie **or**
`Authorization: Bearer <idToken>` from an account with the doctor role. A patient's token gets
**403**.

| Method and path | What it does |
|---|---|
| `GET /queue?sort=&age=` | Open cases with their answers. Default: the recommended order (tier, P(urgent), waiting time). `sort` = `recommended`, `severity` (model tier, then P(urgent)), `oldest`, `pain` or `itch` (highest 0-10 first). `age` = `all`, `0-29`, `30-44`, `45-59`, `60-74`, `75+` or `unknown`. `position` is always the place in the recommended order; `open_cases` counts all open cases, not only those shown |
| `GET /queue/stats` | Counts for the review page's summary |
| `GET /cases/{case_id}` | A case with its answers |
| `GET /cases/{case_id}/photo` | Its photo |
| `POST /cases/{case_id}/decision` | `{"final_tier": "urgent" \| "priority" \| "routine"}`. Closes the case, records which doctor decided, and pushes `case_reviewed` to the patient |
| `POST /session` | Web login: `{"id_token": "..."}` gives a session cookie (doctor accounts only) |
| `POST /login` | Local development login: form fields `username` and `password`, checked against `DOCTOR_USER` / `DOCTOR_PASSWORD`, give a session cookie. Off when those are unset (the cloud). Five wrong passwords lock the address out for 5 minutes (**429**) |
| `POST /logout` | Ends the web session |
| `GET /metrics` | Prometheus counters (no sign-in) |

---

## 5. Server settings (environment variables)

| Variable | Effect |
|---|---|
| `FIREBASE_PROJECT_ID` | Turns on Firebase sign-in (`skinsort-512623`) |
| `FIREBASE_API_KEY` | The project's web API key (public). Used for verification emails and the Firebase login on the web page |
| `CASE_STORE=firestore` | Store cases, decisions, accounts and phones in Firestore. Default: SQLite file `QUEUE_DB` |
| `PHOTO_BUCKET` | Private Cloud Storage bucket for case photos. Default: folder `QUEUE_PHOTOS` |
| `PUSH=fcm` | Send real push notifications. Default: they are only logged |
| `CLINIC_NAME` | Name shown on the login page. Default: "Demo Dermatology Clinic" |
| `DOCTOR_USER`, `DOCTOR_PASSWORD` | Shared local doctor login, for development only. **Leave unset in the cloud** |
| `COOKIE_SECURE=1` | Session cookie only over HTTPS (set in the cloud) |
| `MODEL_DIR` | Exported model folder |

Nothing secret is needed. On Cloud Run, the service's own account signs in to Firestore, Cloud
Storage and FCM, so there are no key files.

---

## 6. Admin and local development

**Make an account a doctor.** Create the user in the Firebase console first
(Authentication → Users → Add user), then run:

```bash
python -m src.serving.admin make-doctor doctor@example.com --project skinsort-512623
```

- `remove-doctor` and `show` work the same way.
- The doctor must sign in again for the change to apply.

**Run locally with real Firebase sign-in.** Cases are still kept in SQLite and pushes are only logged:

```bash
FIREBASE_PROJECT_ID=skinsort-512623 FIREBASE_API_KEY=<web api key> \
  .venv-model/bin/uvicorn src.serving.app:app --port 8080
```

**Test the Firestore store** against the emulator. It needs Java 21; on a Mac with Homebrew:

```bash
JAVA_HOME=/opt/homebrew/opt/openjdk@21 PATH=/opt/homebrew/opt/openjdk@21/bin:$PATH \
  firebase emulators:exec --only firestore --project demo-skinsort \
  ".venv-model/bin/pytest -q tests/test_store_contract.py"
```
