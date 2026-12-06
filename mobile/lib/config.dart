import 'dart:io' show Platform;

/// Build-time settings, passed with `--dart-define-from-file=dart_defines.json` (see README.md).
///
/// - `API_BASE`: the SkinSort server, e.g. `http://127.0.0.1:8080` or the Cloud Run https URL.
/// - `FIREBASE_API_KEY`: the Firebase web API key of project skinsort-512623 (used for sign-in).
class AppConfig {
  const AppConfig({required this.apiBase, required this.firebaseApiKey});

  /// The server's base URL, without a trailing slash.
  final String apiBase;
  final String firebaseApiKey;

  static const String _apiBase = String.fromEnvironment('API_BASE', defaultValue: 'http://127.0.0.1:8080');
  static const String _firebaseApiKey = String.fromEnvironment('FIREBASE_API_KEY');

  factory AppConfig.fromEnvironment() => AppConfig(
        apiBase: hostReachableFromDevice(_apiBase, isAndroid: Platform.isAndroid),
        firebaseApiKey: _firebaseApiKey.trim(),
      );
}

/// The Android emulator reaches the computer it runs on at 10.0.2.2, not 127.0.0.1 or localhost,
/// so one dart_defines.json works for both the iOS simulator and the Android emulator.
String hostReachableFromDevice(String base, {required bool isAndroid}) {
  var url = base.trim().replaceAll(RegExp(r'/+$'), '');
  if (isAndroid) {
    final uri = Uri.tryParse(url);
    if (uri != null && (uri.host == '127.0.0.1' || uri.host == 'localhost')) {
      url = uri.replace(host: '10.0.2.2').toString().replaceAll(RegExp(r'/+$'), '');
    }
  }
  return url;
}
