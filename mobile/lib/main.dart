import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:shared_preferences/shared_preferences.dart';

import 'api/api_client.dart';
import 'app.dart';
import 'auth/auth_client.dart';
import 'auth/session.dart';
import 'config.dart';
import 'photo_picker.dart';
import 'services.dart';

Future<void> main() async {
  WidgetsFlutterBinding.ensureInitialized();
  await SystemChrome.setPreferredOrientations([DeviceOrientation.portraitUp]);
  final prefs = await SharedPreferences.getInstance();
  final config = AppConfig.fromEnvironment();
  final auth = AuthClient(apiKey: config.firebaseApiKey, store: PrefsSessionStore(prefs));
  final services = AppServices(
    auth: auth,
    api: ApiClient(baseUrl: config.apiBase, auth: auth),
    picker: DevicePhotoPicker(),
  );
  runApp(SkinSortApp(services: services));
}
