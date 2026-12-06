import 'dart:async';
import 'dart:convert';
import 'dart:io' show SocketException;
import 'dart:typed_data';

import 'package:http/http.dart' as http;

import '../auth/auth_client.dart';
import 'models.dart';

/// The server answered with an error. [detail] is the server's `{"detail": ...}` text.
class ApiException implements Exception {
  const ApiException(this.statusCode, [this.detail = '']);

  final int statusCode;
  final String detail;

  @override
  String toString() => 'ApiException($statusCode, $detail)';
}

/// The server could not be reached (no connection, timeout).
class NetworkException implements Exception {
  const NetworkException();

  @override
  String toString() => 'NetworkException';
}

/// The SkinSort API, as the signed-in patient (docs/api.md).
///
/// Every signed-in request carries `Authorization: Bearer <ID token>`. On a 401 the token is
/// renewed once and the request sent again; a second 401 signs the patient out and throws
/// [AuthException] `SESSION_ENDED`.
class ApiClient {
  ApiClient({required String baseUrl, required this.auth, http.Client? httpClient})
      : baseUrl = baseUrl.replaceAll(RegExp(r'/+$'), ''),
        _http = httpClient ?? http.Client();

  final String baseUrl;
  final AuthClient auth;
  final http.Client _http;

  // Generous: on Cloud Run the first request after a quiet spell starts the server (~35 s).
  static const _timeout = Duration(seconds: 75);
  static const _uploadTimeout = Duration(seconds: 120);

  /// After this long without an answer, screens say the server may be starting up.
  static const slowAfter = Duration(seconds: 6);

  Uri url(String path) => Uri.parse('$baseUrl${path.startsWith('/') ? path : '/$path'}');

  /// Who am I. [freshToken] renews the ID token first, so a just-confirmed email shows as confirmed.
  Future<Me> me({bool freshToken = false}) async {
    if (freshToken) await auth.idToken(forceRefresh: true);
    final response = await _authed(() => http.Request('GET', url('/me')));
    return Me.fromJson(_json(response));
  }

  /// Registration: creates (or updates) the account record. The first time, the server asks
  /// Firebase to email the "confirm your address" link.
  Future<Me> register({String? name}) async {
    final response = await _authed(() => http.Request('POST', url('/me'))
      ..headers['Content-Type'] = 'application/json'
      ..body = jsonEncode({'name': (name == null || name.trim().isEmpty) ? null : name.trim()}));
    return Me.fromJson(_json(response));
  }

  /// The patient's cases, newest first.
  Future<List<PatientCase>> myCases() async {
    final response = await _authed(() => http.Request('GET', url('/me/cases')));
    final cases = _json(response)['cases'] as List? ?? const [];
    return [for (final c in cases) PatientCase.fromJson(c as Map<String, dynamic>)];
  }

  /// The photo of one of the patient's cases (it needs the sign-in header, so it is fetched, not
  /// linked). Null when the photo is missing.
  Future<Uint8List?> casePhoto(String photoUrl) async {
    final response = await _authed(() => http.Request('GET', url(photoUrl)));
    if (response.statusCode == 404) return null;
    if (response.statusCode != 200) throw _error(response);
    return response.bodyBytes;
  }

  /// Is the photo clear enough? Needs no sign-in, and nothing is stored.
  Future<PhotoCheck> checkPhoto(Uint8List photo, {String filename = 'photo.jpg'}) async {
    final request = http.MultipartRequest('POST', url('/photo-check'))
      ..files.add(http.MultipartFile.fromBytes('photo', photo, filename: filename));
    return PhotoCheck.fromJson(_json(await _send(request, _uploadTimeout)));
  }

  /// Sends a case for the signed-in patient. Returns its reference (case_id).
  ///
  /// Throws [ApiException] 400 (unreadable photo), 413 (too large), 415 (not JPEG / PNG) or
  /// 422 (an answer out of range), and [AuthException] when the patient is signed out: then
  /// nothing was sent.
  Future<String> sendCase(CaseDraft draft) async {
    final response = await _authed(() {
      final request = http.MultipartRequest('POST', url('/cases'))..fields.addAll(draft.fields);
      request.files.add(http.MultipartFile.fromBytes('photo', draft.photo, filename: draft.filename));
      return request;
    }, timeout: _uploadTimeout);
    return _json(response)['case_id'] as String;
  }

  /// Gives or withdraws consent to use one of the patient's cases for training. Returns the
  /// updated case. 404 for a case that is not theirs.
  Future<PatientCase> setTrainingConsent(String caseId, {required bool training}) async {
    final response = await _authed(() => http.Request('POST', url('/me/cases/${Uri.encodeComponent(caseId)}/consent'))
      ..headers['Content-Type'] = 'application/json'
      ..body = jsonEncode({'training': training}));
    return PatientCase.fromJson(_json(response));
  }

  /// Push notifications, for later (see README.md): register this phone's FCM token.
  Future<void> registerDevice(String token, {required String platform}) async {
    final response = await _authed(() => http.Request('POST', url('/me/devices'))
      ..headers['Content-Type'] = 'application/json'
      ..body = jsonEncode({'token': token, 'platform': platform}));
    _json(response);
  }

  /// Push notifications, for later: stop pushes to this phone (call before signing out).
  Future<void> removeDevice(String token) async {
    final response =
        await _authed(() => http.Request('DELETE', url('/me/devices/${Uri.encodeComponent(token)}')));
    _json(response);
  }

  /// Sends a request built by [build] with the patient's ID token; on a 401, renews the token and
  /// tries once more. A request can only be sent once, hence the builder.
  Future<http.Response> _authed(http.BaseRequest Function() build, {Duration timeout = _timeout}) async {
    Future<http.Response> attempt({required bool force}) async {
      final token = await auth.idToken(forceRefresh: force);
      if (token == null) throw const AuthException('SIGNED_OUT');
      final request = build()..headers['Authorization'] = 'Bearer $token';
      return _send(request, timeout);
    }

    final first = await attempt(force: false);
    if (first.statusCode != 401) return first;
    final again = await attempt(force: true);
    if (again.statusCode == 401) {
      await auth.signOut();
      throw const AuthException('SESSION_ENDED');
    }
    return again;
  }

  Future<http.Response> _send(http.BaseRequest request, Duration timeout) async {
    try {
      final streamed = await _http.send(request).timeout(timeout);
      return await http.Response.fromStream(streamed).timeout(timeout);
    } on TimeoutException {
      throw const NetworkException();
    } on SocketException {
      throw const NetworkException();
    } on http.ClientException {
      throw const NetworkException();
    }
  }

  Map<String, dynamic> _json(http.Response response) {
    if (response.statusCode < 200 || response.statusCode >= 300) throw _error(response);
    final body = jsonDecode(utf8.decode(response.bodyBytes));
    return body is Map<String, dynamic> ? body : <String, dynamic>{};
  }

  static ApiException _error(http.Response response) {
    var detail = '';
    try {
      final body = jsonDecode(utf8.decode(response.bodyBytes));
      if (body is Map && body['detail'] != null) detail = '${body['detail']}';
    } on FormatException {
      // not JSON (a proxy's error page): the status code says enough
    }
    return ApiException(response.statusCode, detail);
  }
}
