import 'dart:async';
import 'dart:convert';
import 'dart:io' show SocketException;

import 'package:http/http.dart' as http;

import 'session.dart';

/// A sign-in problem, with a message a patient can act on.
class AuthException implements Exception {
  const AuthException(this.code);

  final String code;

  /// Firebase's error codes, in words a patient can act on (the same as the website,
  /// src/serving/web/patient-auth.js).
  static const messages = {
    'EMAIL_EXISTS': 'An account with this email already exists. Sign in instead.',
    'INVALID_LOGIN_CREDENTIALS': 'Wrong email or password.',
    'EMAIL_NOT_FOUND': 'Wrong email or password.',
    'INVALID_PASSWORD': 'Wrong email or password.',
    'INVALID_EMAIL': 'Enter a valid email address.',
    'MISSING_EMAIL': 'Enter your email address.',
    'MISSING_PASSWORD': 'Enter a password.',
    'WEAK_PASSWORD': 'Choose a password of at least 8 characters.',
    'USER_DISABLED': 'This account has been switched off. Please contact the clinic.',
    'TOO_MANY_ATTEMPTS_TRY_LATER': 'Too many attempts. Wait a few minutes and try again.',
    'OPERATION_NOT_ALLOWED': 'Accounts are not available right now.',
    'NOT_SET_UP': 'Patient accounts are not set up in this app (no Firebase API key).',
    'SESSION_ENDED': 'You have been signed out. Please sign in again.',
    'SIGNED_OUT': 'Please sign in first.',
    'NETWORK': 'Could not reach the sign-in service. Check your connection and try again.',
  };

  String get message => messages[code] ?? 'Something went wrong. Please try again.';

  /// The patient is no longer signed in and must sign in again.
  bool get signedOut => code == 'SESSION_ENDED' || code == 'SIGNED_OUT';

  bool get wrongCredentials => message == messages['INVALID_LOGIN_CREDENTIALS'];

  @override
  String toString() => 'AuthException($code)';
}

/// Patient sign-in with Firebase Authentication's REST API (email and password), the same way
/// as the website. The app sends the ID token to the SkinSort API as `Authorization: Bearer`.
///
/// No firebase_auth package: the app has no native Firebase configuration files.
class AuthClient {
  AuthClient({
    required this.apiKey,
    required this._store,
    http.Client? httpClient,
    DateTime Function()? clock,
  })  : _http = httpClient ?? http.Client(),
        _now = clock ?? DateTime.now;

  static const identityUrl = 'https://identitytoolkit.googleapis.com/v1/accounts:';
  static const refreshUrl = 'https://securetoken.googleapis.com/v1/token';
  static const _timeout = Duration(seconds: 20);

  final String apiKey;
  final SessionStore _store;
  final http.Client _http;
  final DateTime Function() _now;
  Future<String>? _refreshing;

  bool get enabled => apiKey.isNotEmpty;

  /// The signed-in patient, or null.
  Session? get current => _store.read();

  Future<Session> signUp(String email, String password) async {
    final body = await _identity('signUp', {'email': email, 'password': password, 'returnSecureToken': true});
    return _remember(body, email);
  }

  Future<Session> signIn(String email, String password) async {
    final body = await _identity(
        'signInWithPassword', {'email': email, 'password': password, 'returnSecureToken': true});
    return _remember(body, email);
  }

  /// Firebase emails a reset link (it answers the same whether or not the account exists).
  Future<void> sendPasswordReset(String email) =>
      _identity('sendOobCode', {'requestType': 'PASSWORD_RESET', 'email': email});

  /// Sends the "confirm your email" message again. The first one is sent by the server on
  /// registration (POST /me), so the app never sends it right after sign-up.
  Future<void> resendVerification() async {
    final token = await idToken();
    if (token == null) throw const AuthException('SIGNED_OUT');
    await _identity('sendOobCode', {'requestType': 'VERIFY_EMAIL', 'idToken': token});
  }

  /// A valid ID token, renewed when it is about to expire (or when [forceRefresh] is set, e.g.
  /// after the API answered 401). Null when nobody is signed in.
  Future<String?> idToken({bool forceRefresh = false}) async {
    final session = _store.read();
    if (session == null || !enabled) return null;
    if (!forceRefresh && session.isFresh(_now())) return session.idToken;
    // several requests may find the token expired at once: renew it only once
    return _refreshing ??= _refresh(session).whenComplete(() => _refreshing = null);
  }

  Future<void> signOut() => _store.clear();

  Future<String> _refresh(Session session) async {
    final http.Response response;
    try {
      response = await _http.post(
        Uri.parse('$refreshUrl?key=${Uri.encodeQueryComponent(apiKey)}'),
        headers: {'Content-Type': 'application/x-www-form-urlencoded'},
        body: 'grant_type=refresh_token&refresh_token=${Uri.encodeQueryComponent(session.refreshToken)}',
      ).timeout(_timeout);
    } on Exception catch (e) {
      throw _networkOr(e);
    }
    if (response.statusCode >= 400 && response.statusCode < 500) {
      await signOut(); // password changed, account removed or switched off
      throw const AuthException('SESSION_ENDED');
    }
    if (response.statusCode != 200) throw const AuthException('NETWORK');
    final body = jsonDecode(response.body) as Map<String, dynamic>;
    final renewed = Session(
      idToken: body['id_token'] as String,
      refreshToken: body['refresh_token'] as String,
      uid: (body['user_id'] ?? session.uid) as String,
      email: session.email,
      expiresAt: _expiry(body['expires_in']),
    );
    await _store.write(renewed);
    return renewed.idToken;
  }

  Future<Map<String, dynamic>> _identity(String method, Map<String, Object> payload) async {
    if (!enabled) throw const AuthException('NOT_SET_UP');
    final http.Response response;
    try {
      response = await _http
          .post(
            Uri.parse('$identityUrl$method?key=${Uri.encodeQueryComponent(apiKey)}'),
            headers: {'Content-Type': 'application/json'},
            body: jsonEncode(payload),
          )
          .timeout(_timeout);
    } on Exception catch (e) {
      throw _networkOr(e);
    }
    Map<String, dynamic> body;
    try {
      body = jsonDecode(response.body) as Map<String, dynamic>;
    } on FormatException {
      body = const {};
    }
    if (response.statusCode != 200) {
      // e.g. "WEAK_PASSWORD : Password should be at least 6 characters"
      final error = body['error'];
      final message = error is Map ? (error['message'] ?? '').toString() : '';
      throw AuthException(message.split(' ').first.trim());
    }
    return body;
  }

  Future<Session> _remember(Map<String, dynamic> body, String email) async {
    final session = Session(
      idToken: body['idToken'] as String,
      refreshToken: body['refreshToken'] as String,
      uid: (body['localId'] ?? '') as String,
      email: (body['email'] ?? email) as String,
      expiresAt: _expiry(body['expiresIn']),
    );
    await _store.write(session);
    return session;
  }

  /// Firebase gives the lifetime in seconds, as a string; renew a minute early.
  DateTime _expiry(Object? seconds) {
    final lifetime = int.tryParse('$seconds') ?? 3600;
    return _now().add(Duration(seconds: lifetime - 60));
  }

  static Exception _networkOr(Exception e) =>
      e is TimeoutException || e is SocketException || e is http.ClientException ? const AuthException('NETWORK') : e;
}
