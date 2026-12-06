import 'dart:convert';

import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:http/http.dart' as http;
import 'package:skinsort_patient/api/api_client.dart';
import 'package:skinsort_patient/auth/auth_client.dart';
import 'package:skinsort_patient/auth/session.dart';
import 'package:skinsort_patient/photo_picker.dart';
import 'package:skinsort_patient/services.dart';
import 'package:skinsort_patient/theme.dart';

/// A real 1x1 PNG, so the "JPEG or PNG" check and image widgets accept it.
final tinyPng = base64Decode(
    'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==');

Session freshSession({String token = 'token-1', Duration validFor = const Duration(hours: 1)}) => Session(
      idToken: token,
      refreshToken: 'refresh-1',
      uid: 'uid-1',
      email: 'asha@example.com',
      expiresAt: DateTime.now().add(validFor),
    );

class FakePicker implements PhotoPicker {
  FakePicker([Uint8List? bytes]) : bytes = bytes ?? tinyPng;

  final Uint8List bytes;
  int picks = 0;

  @override
  Future<PickedPhoto?> pick({required bool camera}) async {
    picks++;
    return PickedPhoto(bytes, 'spot.png');
  }
}

AppServices testServices(http.Client client, {Session? session, PhotoPicker? picker}) {
  final auth = AuthClient(apiKey: 'test-key', store: MemorySessionStore(session ?? freshSession()), httpClient: client);
  return AppServices(
    auth: auth,
    api: ApiClient(baseUrl: 'http://api.test', auth: auth, httpClient: client),
    picker: picker ?? FakePicker(),
  );
}

Widget testApp(AppServices services, Widget home) =>
    Services(services: services, child: MaterialApp(theme: buildTheme(), home: home));

/// A phone-sized screen with animations switched off (as with "reduce motion"), so looping
/// animations stand still.
void phoneScreen(WidgetTester tester) {
  tester.view.physicalSize = const Size(1206, 2622);
  tester.view.devicePixelRatio = 3;
  tester.platformDispatcher.accessibilityFeaturesTestValue = const FakeAccessibilityFeatures(disableAnimations: true);
  addTearDown(tester.view.reset);
  addTearDown(tester.platformDispatcher.clearAccessibilityFeaturesTestValue);
}

http.Response json(Object body, [int status = 200]) =>
    http.Response(jsonEncode(body), status, headers: {'content-type': 'application/json'});

/// The parts of a multipart/form-data request: text fields, and files as (filename, bytes).
({Map<String, String> fields, Map<String, (String, List<int>)> files}) multipart(http.Request request) {
  final boundary = RegExp(r'boundary=(.+)$').firstMatch(request.headers['content-type']!)!.group(1)!;
  final body = latin1.decode(request.bodyBytes);
  final fields = <String, String>{};
  final files = <String, (String, List<int>)>{};
  for (final part in body.split('--$boundary')) {
    final split = part.indexOf('\r\n\r\n');
    if (split < 0) continue;
    final headers = part.substring(0, split);
    var value = part.substring(split + 4);
    if (value.endsWith('\r\n')) value = value.substring(0, value.length - 2);
    final name = RegExp(r'name="([^"]*)"').firstMatch(headers)!.group(1)!;
    final filename = RegExp(r'filename="([^"]*)"').firstMatch(headers)?.group(1);
    if (filename == null) {
      fields[name] = utf8.decode(latin1.encode(value));
    } else {
      files[name] = (filename, latin1.encode(value));
    }
  }
  return (fields: fields, files: files);
}

/// Pumps frames for [ms] milliseconds (pumpAndSettle would wait for spinners forever).
Future<void> settle(WidgetTester tester, [int ms = 600]) async {
  for (var t = 0; t < ms; t += 50) {
    await tester.pump(const Duration(milliseconds: 50));
  }
}
