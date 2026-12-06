import 'dart:convert';

import 'package:shared_preferences/shared_preferences.dart';

/// A signed-in patient: Firebase's one-hour ID token and the refresh token that renews it.
class Session {
  const Session({
    required this.idToken,
    required this.refreshToken,
    required this.uid,
    required this.email,
    required this.expiresAt,
  });

  final String idToken;
  final String refreshToken;
  final String uid;
  final String email;

  /// When to renew the ID token (a minute before Firebase says it expires).
  final DateTime expiresAt;

  bool isFresh(DateTime now) => now.isBefore(expiresAt);

  Map<String, Object> toJson() => {
        'idToken': idToken,
        'refreshToken': refreshToken,
        'uid': uid,
        'email': email,
        'expiresAt': expiresAt.millisecondsSinceEpoch,
      };

  static Session? fromJson(Object? json) {
    if (json is! Map) return null;
    final idToken = json['idToken'], refreshToken = json['refreshToken'], expiresAt = json['expiresAt'];
    if (idToken is! String || refreshToken is! String || expiresAt is! int) return null;
    return Session(
      idToken: idToken,
      refreshToken: refreshToken,
      uid: (json['uid'] ?? '') as String,
      email: (json['email'] ?? '') as String,
      expiresAt: DateTime.fromMillisecondsSinceEpoch(expiresAt),
    );
  }
}

/// Where the session is kept between app launches.
abstract class SessionStore {
  Session? read();
  Future<void> write(Session session);
  Future<void> clear();
}

/// The session in shared_preferences, under the same key the website uses in localStorage.
class PrefsSessionStore implements SessionStore {
  PrefsSessionStore(this._prefs);

  static const key = 'skinsort.patient';
  final SharedPreferences _prefs;

  @override
  Session? read() {
    final raw = _prefs.getString(key);
    if (raw == null) return null;
    try {
      return Session.fromJson(jsonDecode(raw));
    } on FormatException {
      return null;
    }
  }

  @override
  Future<void> write(Session session) => _prefs.setString(key, jsonEncode(session.toJson()));

  @override
  Future<void> clear() => _prefs.remove(key);
}

/// For tests.
class MemorySessionStore implements SessionStore {
  MemorySessionStore([this._session]);

  Session? _session;

  @override
  Session? read() => _session;

  @override
  Future<void> write(Session session) async => _session = session;

  @override
  Future<void> clear() async => _session = null;
}
