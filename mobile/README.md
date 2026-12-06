# SkinSort patient app (Flutter)

The native version of the website's patient flow, for iOS and Android. A patient creates an account,
sends one photo of a skin spot with six short answers, and follows the case in **My cases**. Patients
only ever see "Waiting for a dermatologist" or "Reviewed": never a tier, a score or a place in the
queue. Dermatologists keep using the website (`/review`). This is a student project
(IE7374 MLOps, Team 18), not a medical device.

The API contract is [`docs/api.md`](../docs/api.md). Sign-in mirrors the website's
[`patient-auth.js`](../src/serving/web/patient-auth.js): Firebase Authentication's REST API, called
with `http`, with no `firebase_auth` package and no native Firebase configuration files.

## Screens

| Screen | File | What it does |
|---|---|---|
| Welcome | `lib/screens/welcome_screen.dart` | Brand, "how it works" in three steps, create account / sign in, the "not a medical device" note |
| Sign in / Create account | `lib/screens/sign_in_screen.dart` | Optional name, email, password (8+ characters, show / hide), forgot password. After Firebase: `GET /me`, then `POST /me {name}` to register (the server sends the verification email). A dermatologist account is signed out again and told to use the website |
| My cases (home) | `lib/screens/my_cases_screen.dart` | Status badge, sent and reviewed times, reference (tap to copy), answers, photo thumbnail (tap to zoom), and whether the case may be used to improve SkinSort, with "Stop using it" / "Allow it" (`POST /me/cases/{id}/consent`). Pull to refresh, refresh every minute and when the app comes back, empty state, "confirm your email" banner with "Send it again", sign out |
| Send a photo | `lib/screens/send_photo_screen.dart` | Take or choose a photo, `POST /photo-check` feedback ("send anyway" if it has problems), the six questions (itch and pain 0-10; grown, changed, bled, raised yes / no / not sure), optional sex and age, a review step with the optional, unticked "help improve SkinSort" box (sent as `consent_training=yes` only when ticked), `POST /cases`, then the done screen with the reference |

Other code: `lib/auth/` (Firebase REST sign-in, session in shared_preferences, token refresh),
`lib/api/` (the API client: Bearer token, one retry after a 401, multipart upload), `lib/theme.dart`
(colours from `src/serving/web/skinsort.css`), `lib/widgets/` (cards, pills, the 0-10 scale, the case card),
`lib/push.dart` (where push notifications plug in later).

Errors are handled the way the website does: a 401 renews the ID token once and retries; a second
401 signs the patient out. If that happens while sending, the app says "nothing was sent", lets the
patient sign in again on top of the form, and keeps the photo and answers. 413, 415 and 422 get
plain messages. On Cloud Run the first request after a quiet spell can take ~35 s, so timeouts are
generous (75 s, 120 s for uploads) and the screens say "Waking up the server…" after 6 s.

## Configuration

Settings are passed at build time with `--dart-define-from-file`. Nothing secret is committed:

```bash
cd mobile
cp dart_defines.example.json dart_defines.json   # gitignored
# then edit dart_defines.json:
#   API_BASE          the server, e.g. https://skinsort-308908311885.us-central1.run.app
#                     or a local one, e.g. http://127.0.0.1:8080
#   FIREBASE_API_KEY  the Firebase web API key of project skinsort-512623
```

`FIREBASE_API_KEY` is the public web key (the same one the website serves in `/auth-config.js`),
but keep it out of git anyway: GitHub's secret scanner flags Google API keys.

For a local server, `http://127.0.0.1:<port>` works on the iOS simulator as is. On the Android
emulator the app swaps 127.0.0.1 / localhost for 10.0.2.2 (the computer, seen from the emulator),
so the same file works for both.

## Run it

Flutter 3.47 (Dart 3.13). From `mobile/`:

```bash
flutter pub get

# iOS simulator
open -a Simulator            # or: xcrun simctl boot "iPhone 18 Pro"
flutter run -d "iPhone 18 Pro" --dart-define-from-file=dart_defines.json

# Android emulator
flutter emulators --launch Medium_Phone_API_37.0
flutter run -d emulator-5554 --dart-define-from-file=dart_defines.json
```

A local server with real Firebase sign-in, from the repository root (cases stay in SQLite):

```bash
FIREBASE_PROJECT_ID=skinsort-512623 FIREBASE_API_KEY=<web api key> \
DOCTOR_USER=doctor DOCTOR_PASSWORD=demo-pass \
  .venv-model/bin/uvicorn src.serving.app:app --port 8080
```

To try the gallery on the simulator, add a photo first: `xcrun simctl addmedia booted spot.jpg`.
The simulator has no camera, so "Take a photo" says so and offers the gallery instead.

## Tests

```bash
flutter analyze
flutter test                 # unit and widget tests, no network
```

- `test/auth_client_test.dart`: Firebase sign-in and sign-up requests, error messages, token refresh
  (also several at once), a refused refresh token signs out.
- `test/api_client_test.dart`: Bearer header, 401 → renew → retry, second 401 → `SESSION_ENDED`,
  the multipart fields of `POST /cases` (`consent_training` only when ticked), the consent toggle,
  photo check, photos, the push endpoints.
- `test/widgets_test.dart`: the questions form, the whole send flow (photo check, retake, review,
  send, reference), age validation, "signed out, nothing was sent", the consent box (unticked,
  kept after "Change something"), the case card's consent states and toggle (and its error), and
  My cases never showing a tier or a score even if the server sent one.

### End-to-end test

`integration_test/e2e_test.dart` drives the real app on a simulator against a real server and
Firebase: create an account, photo check (a blurry photo, then a clear one), questions, review,
send, My cases, sign out, a wrong password, sign in again. It creates a real account and a real case,
so point it at a scratch server and delete the account afterwards. The photos are files on the
computer (the native photo picker cannot be driven from a Flutter test):

```bash
flutter test integration_test/e2e_test.dart -d "iPhone 18 Pro" \
  --dart-define-from-file=dart_defines.json \
  --dart-define=E2E_EMAIL=skinsort-flutter-$(openssl rand -hex 4)@example.com \
  --dart-define=E2E_PASSWORD=<a new password> \
  --dart-define=E2E_PHOTO=/absolute/path/to/spot.jpg \
  --dart-define=E2E_PHOTO_BLURRY=/absolute/path/to/blurry.jpg   # optional
```

It prints `E2E_SHOT:<name>` at each screen (a script can take `xcrun simctl io booted screenshot`
then). With `--dart-define=E2E_REVIEW=true` it prints `E2E_DECIDE:<case id>` and waits for a
dermatologist decision (`POST /cases/<id>/decision` as the doctor) to show as "Reviewed". With
`--dart-define=E2E_CONSENT=true` it ticks the training consent, checks the card says so, taps
"Stop using it" and prints `E2E_CONSENT_OFF:<case id>` (needs a server with the consent endpoint).

To delete a test account: sign in with `accounts:signInWithPassword`, then
`POST https://identitytoolkit.googleapis.com/v1/accounts:delete?key=<key>` with `{"idToken": "..."}`.

## Platform settings

- Bundle id / application id: `com.skinsort.patient`; display name "SkinSort"; iOS and Android only.
- iOS `Info.plist`: camera and photo library usage strings; `NSAllowsLocalNetworking` so plain
  http works only to local addresses (every other address, e.g. Cloud Run, stays https only);
  portrait on iPhone.
- Android: `INTERNET` permission. Debug builds only (`src/debug`) allow plain http to 10.0.2.2,
  127.0.0.1 and localhost through a network security config; release builds are https only.
- App icon and launch colour come from the SkinSort mark and the aqua background.
- Font: Plus Jakarta Sans, bundled in `assets/fonts` (SIL Open Font License), so nothing is fetched at run time.

## Push notifications (not switched on yet)

The server already sends `case_received` and `case_reviewed` pushes (docs/api.md, section 3). The
app does not register for them yet, because `firebase_messaging` needs native Firebase configuration
files that the team has not created, and pushes to iPhones need the paid Apple Developer Program.
The code is ready for it:

1. In the Firebase console (project `skinsort-512623`), add an iOS app (`com.skinsort.patient`) and
   an Android app (`com.skinsort.patient`); run `flutterfire configure --project=skinsort-512623`.
2. Add `firebase_core` and `firebase_messaging`, and call `Firebase.initializeApp()` in `main.dart`.
3. Write a `PushRegistration` (see `lib/push.dart`) whose `afterSignIn` asks for permission, gets the
   FCM token, calls `api.registerDevice(token, platform: 'ios' | 'android')` (`POST /me/devices`)
   and listens to `onTokenRefresh`; and whose `beforeSignOut` calls `api.removeDevice(token)`
   (`DELETE /me/devices/{token}`). Pass it as `push:` to `AppServices` in `main.dart`. Both hooks
   are already called on sign-in and sign-out, and both API calls are written and tested.
4. When a notification is tapped, open My cases (`data.case_id` names the case).
5. iOS: enable the Push Notifications capability and upload an APNs key to Firebase.

The rest of the sign-in stays as it is (REST): Firebase Auth and Firebase Messaging are independent.

## Before a store release

- iOS: Apple Developer Program membership, a signing team in Xcode, an App Store Connect record,
  a privacy manifest and App Privacy answers (photos and health-related answers are collected), and
  screenshots. Android: a release keystore (`android/key.properties`, gitignored) and a Play
  Console listing.
- The session (ID and refresh token) is kept in shared_preferences, like the website's localStorage.
  For a production app, consider `flutter_secure_storage` (Keychain / Keystore) instead.
- An in-app "delete my account" option is required by both stores for apps with sign-up; the API
  has no endpoint for it yet.
