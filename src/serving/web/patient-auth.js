/* Patient sign-in for the website, done the same way as in the mobile app: Firebase Authentication
 * (email + password) through its REST API, and the ID token sent to our API as
 * "Authorization: Bearer <token>". See docs/api.md.
 *
 * The session (a one-hour ID token and the refresh token that renews it) is kept in this browser's
 * localStorage, as Firebase's own web SDK does. Needs window.SKINSORT_AUTH from /auth-config.js.
 */
var PatientAuth = (function () {
  var KEY = "skinsort.patient";
  var IDENTITY = "https://identitytoolkit.googleapis.com/v1/accounts:";
  var REFRESH = "https://securetoken.googleapis.com/v1/token";
  var config = (window.SKINSORT_AUTH || {}).firebase || null;

  // Firebase's error codes, in words a patient can act on
  var MESSAGES = {
    EMAIL_EXISTS: "An account with this email already exists. Sign in instead.",
    INVALID_LOGIN_CREDENTIALS: "Wrong email or password.",
    EMAIL_NOT_FOUND: "Wrong email or password.",
    INVALID_PASSWORD: "Wrong email or password.",
    INVALID_EMAIL: "Enter a valid email address.",
    MISSING_PASSWORD: "Enter a password.",
    WEAK_PASSWORD: "Choose a password of at least 8 characters.",
    USER_DISABLED: "This account has been switched off. Please contact the clinic.",
    TOO_MANY_ATTEMPTS_TRY_LATER: "Too many attempts. Wait a few minutes and try again.",
    OPERATION_NOT_ALLOWED: "Accounts are not available right now.",
    NOT_SET_UP: "Patient accounts are not set up on this server.",
    SESSION_ENDED: "You have been signed out. Please sign in again.",
    SIGNED_OUT: "Please sign in first.",
    NETWORK: "Could not reach the sign-in service. Check your connection and try again."
  };

  function problem(code) {
    var error = new Error(MESSAGES[code] || "Something went wrong. Please try again.");
    error.code = code;
    return error;
  }

  function load() {
    try { return JSON.parse(window.localStorage.getItem(KEY) || "null"); } catch (e) { return null; }
  }
  function save(session) { window.localStorage.setItem(KEY, JSON.stringify(session)); return session; }
  function signOut() { window.localStorage.removeItem(KEY); }
  function expiry(seconds) { return Date.now() + (Number(seconds) - 60) * 1000; }   // renew a minute early

  function firebase(method, payload) {
    if (!config) { return Promise.reject(problem("NOT_SET_UP")); }
    return fetch(IDENTITY + method + "?key=" + encodeURIComponent(config.apiKey), {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload)
    }).then(function (response) {
      return response.json().then(function (body) {
        if (!response.ok) { throw problem(((body.error && body.error.message) || "").split(" ")[0]); }
        return body;
      });
    }, function () { throw problem("NETWORK"); });
  }

  function remember(body, email) {
    return save({ idToken: body.idToken, refreshToken: body.refreshToken, uid: body.localId,
                  email: body.email || email, expiresAt: expiry(body.expiresIn) });
  }

  function refresh(session) {
    return fetch(REFRESH + "?key=" + encodeURIComponent(config.apiKey), {
      method: "POST", headers: { "Content-Type": "application/x-www-form-urlencoded" },
      body: "grant_type=refresh_token&refresh_token=" + encodeURIComponent(session.refreshToken)
    }).then(function (response) {
      if (!response.ok) { signOut(); throw problem("SESSION_ENDED"); }   // password changed, account removed
      return response.json();
    }, function () { throw problem("NETWORK"); }).then(function (body) {
      return save({ idToken: body.id_token, refreshToken: body.refresh_token, uid: body.user_id,
                    email: session.email, expiresAt: expiry(body.expires_in) }).idToken;
    });
  }

  // a valid ID token (renewed when it is about to expire), or null when nobody is signed in
  function token(force) {
    var session = load();
    if (!session || !config) { return Promise.resolve(null); }
    if (!force && Date.now() < session.expiresAt) { return Promise.resolve(session.idToken); }
    return refresh(session);
  }

  // fetch() our API as the signed-in patient; on a 401, renew the token once and try again
  function api(path, options) {
    options = options || {};
    function attempt(force) {
      return token(force).then(function (idToken) {
        if (!idToken) { throw problem("SIGNED_OUT"); }
        var headers = Object.assign({}, options.headers || {}, { Authorization: "Bearer " + idToken });
        return fetch(path, Object.assign({}, options, { headers: headers }));
      });
    }
    return attempt(false).then(function (response) {
      if (response.status !== 401) { return response; }
      return attempt(true).then(function (again) {
        if (again.status === 401) { signOut(); throw problem("SESSION_ENDED"); }
        return again;
      });
    });
  }

  return {
    enabled: function () { return !!config; },
    current: load,
    signUp: function (email, password) {
      return firebase("signUp", { email: email, password: password, returnSecureToken: true })
        .then(function (body) { return remember(body, email); });
    },
    signIn: function (email, password) {
      return firebase("signInWithPassword", { email: email, password: password, returnSecureToken: true })
        .then(function (body) { return remember(body, email); });
    },
    resetPassword: function (email) { return firebase("sendOobCode", { requestType: "PASSWORD_RESET", email: email }); },
    resendVerification: function () {
      return token(false).then(function (idToken) {
        if (!idToken) { throw problem("SIGNED_OUT"); }
        return firebase("sendOobCode", { requestType: "VERIFY_EMAIL", idToken: idToken });
      });
    },
    signOut: signOut,
    token: token,
    api: api,
    // only same-site paths, so ?next= can never send someone to another website
    safeNext: function (value, fallback) {
      return value && value.charAt(0) === "/" && value.charAt(1) !== "/" && value.charAt(1) !== "\\" ? value : fallback;
    }
  };
})();
