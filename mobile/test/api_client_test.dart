import 'dart:convert';

import 'package:flutter_test/flutter_test.dart';
import 'package:http/http.dart' as http;
import 'package:http/testing.dart';
import 'package:skinsort_patient/api/api_client.dart';
import 'package:skinsort_patient/api/models.dart';
import 'package:skinsort_patient/auth/auth_client.dart';
import 'package:skinsort_patient/auth/session.dart';
import 'package:skinsort_patient/config.dart';

import 'helpers.dart';

const refreshUrl = 'https://securetoken.googleapis.com/v1/token?key=test-key';

/// An API client with a signed-in patient; [handler] answers both Firebase and the API.
(ApiClient, MemorySessionStore) client(Future<http.Response> Function(http.Request request) handler) {
  final store = MemorySessionStore(freshSession(token: 'token-1'));
  final mock = MockClient(handler);
  final auth = AuthClient(apiKey: 'test-key', store: store, httpClient: mock);
  return (ApiClient(baseUrl: 'http://api.test/', auth: auth, httpClient: mock), store);
}

void main() {
  test('sends the ID token as a Bearer header', () async {
    final (api, _) = client((request) async {
      expect(request.url.toString(), 'http://api.test/me');
      expect(request.headers['Authorization'], 'Bearer token-1');
      return json({'uid': 'uid-1', 'role': 'patient', 'email': 'a@example.com', 'email_verified': false, 'registered': true});
    });
    final me = await api.me();
    expect(me.registered, isTrue);
    expect(me.isDoctor, isFalse);
    expect(me.emailVerified, isFalse);
  });

  test('POST /me registers with the optional name', () async {
    final (api, _) = client((request) async {
      expect(request.method, 'POST');
      expect(jsonDecode(request.body), {'name': 'Asha'});
      return json({'uid': 'uid-1', 'role': 'patient', 'registered': true, 'created': true});
    });
    await api.register(name: ' Asha ');
  });

  group('401', () {
    test('renews the token once and sends the request again', () async {
      final calls = <String>[];
      final (api, store) = client((request) async {
        if (request.url.toString() == refreshUrl) {
          calls.add('refresh');
          return json({'id_token': 'token-2', 'refresh_token': 'refresh-2', 'user_id': 'uid-1', 'expires_in': '3600'});
        }
        calls.add('${request.url.path} ${request.headers['Authorization']}');
        return request.headers['Authorization'] == 'Bearer token-2'
            ? json({'cases': []})
            : json({'detail': 'your sign-in has expired'}, 401);
      });

      expect(await api.myCases(), isEmpty);
      expect(calls, ['/me/cases Bearer token-1', 'refresh', '/me/cases Bearer token-2']);
      expect(store.read()!.idToken, 'token-2');
    });

    test('a second 401 signs the patient out: SESSION_ENDED', () async {
      var cases = 0;
      final (api, store) = client((request) async {
        if (request.url.toString() == refreshUrl) {
          return json({'id_token': 'token-2', 'refresh_token': 'refresh-2', 'user_id': 'uid-1', 'expires_in': '3600'});
        }
        cases++;
        return json({'detail': 'sign in required'}, 401);
      });

      await expectLater(
        api.sendCase(CaseDraft(photo: tinyPng, filename: 'spot.png', answers: const {})),
        throwsA(isA<AuthException>().having((e) => e.code, 'code', 'SESSION_ENDED')),
      );
      expect(cases, 2); // tried, renewed, tried once more; the server stored nothing
      expect(store.read(), isNull);
    });

    test('signed out already: SIGNED_OUT without calling the server', () async {
      var calls = 0;
      final store = MemorySessionStore();
      final mock = MockClient((_) async {
        calls++;
        return json({});
      });
      final api = ApiClient(
          baseUrl: 'http://api.test', auth: AuthClient(apiKey: 'k', store: store, httpClient: mock), httpClient: mock);
      await expectLater(api.myCases(), throwsA(isA<AuthException>().having((e) => e.code, 'code', 'SIGNED_OUT')));
      expect(calls, 0);
    });
  });

  test('POST /cases is multipart with the photo, the six answers, sex and age', () async {
    late http.Request sent;
    final (api, _) = client((request) async {
      sent = request;
      return json({'case_id': '3c147f88fcab', 'status': 'received'}, 201);
    });

    final caseId = await api.sendCase(CaseDraft(
      photo: tinyPng,
      filename: 'spot.png',
      answers: const {'q_itch': '7', 'q_grew': 'yes', 'q_hurt': '0', 'q_bleed': 'no'},
      sex: 'female',
      age: ' 34 ',
    ));

    expect(caseId, '3c147f88fcab');
    expect(sent.method, 'POST');
    expect(sent.url.toString(), 'http://api.test/cases');
    expect(sent.headers['Authorization'], 'Bearer token-1');
    expect(sent.headers['content-type'], startsWith('multipart/form-data; boundary='));
    final parts = multipart(sent);
    expect(parts.fields, {
      'q_itch': '7',
      'q_grew': 'yes',
      'q_hurt': '0',
      'q_changed': '', // not sure
      'q_bleed': 'no',
      'q_elevation': '',
      'sex': 'female',
      'age': '34',
    });
    expect(parts.files['photo']!.$1, 'spot.png');
    expect(parts.files['photo']!.$2, tinyPng);
  });

  group('training consent', () {
    test('consent_training=yes is sent only when the patient ticked the box', () async {
      final sent = <http.Request>[];
      final (api, _) = client((request) async {
        sent.add(request);
        return json({'case_id': 'c${sent.length}', 'status': 'received'}, 201);
      });
      await api.sendCase(CaseDraft(photo: tinyPng, filename: 'a.png', answers: const {}));
      await api.sendCase(CaseDraft(photo: tinyPng, filename: 'b.png', answers: const {}, consentTraining: true));

      expect(multipart(sent[0]).fields.containsKey('consent_training'), isFalse); // left out: "no"
      expect(multipart(sent[1]).fields['consent_training'], 'yes');
    });

    test('POST /me/cases/{id}/consent with {"training": ...} returns the updated case', () async {
      late http.Request sent;
      final (api, _) = client((request) async {
        sent = request;
        return json({
          'case_id': 'aaa111bbb222',
          'submitted_at': '2026-12-05T10:02:11+00:00',
          'status': 'waiting',
          'reviewed_at': null,
          'answers': {'q_itch': '7'},
          'photo_url': '/me/cases/aaa111bbb222/photo',
          'consent_training': false,
        });
      });

      final updated = await api.setTrainingConsent('aaa111bbb222', training: false);

      expect(sent.method, 'POST');
      expect(sent.url.toString(), 'http://api.test/me/cases/aaa111bbb222/consent');
      expect(sent.headers['Authorization'], 'Bearer token-1');
      expect(sent.headers['content-type'], startsWith('application/json'));
      expect(jsonDecode(sent.body), {'training': false});
      expect(updated.consentTraining, isFalse);
      expect(updated.caseId, 'aaa111bbb222');
    });

    test('someone else\'s case: 404', () async {
      final (api, _) = client((_) async => json({'detail': 'no case x'}, 404));
      await expectLater(api.setTrainingConsent('x', training: true),
          throwsA(isA<ApiException>().having((e) => e.statusCode, 'statusCode', 404)));
    });

    test('GET /me/cases reads consent_training (missing means no)', () async {
      final (api, _) = client((_) async => json({
            'cases': [
              {'case_id': 'a', 'submitted_at': '2026-12-05T10:00:00+00:00', 'status': 'waiting', 'answers': {}, 'consent_training': true},
              {'case_id': 'b', 'submitted_at': '2026-12-04T10:00:00+00:00', 'status': 'waiting', 'answers': {}},
            ]
          }));
      final cases = await api.myCases();
      expect([for (final c in cases) c.consentTraining], [true, false]);
    });
  });

  test('422 and other errors carry the status and detail', () async {
    final (api, _) = client((_) async => json({'detail': 'q_itch must be 0-10'}, 422));
    await expectLater(
      api.sendCase(CaseDraft(photo: tinyPng, filename: 'x.png', answers: const {'q_itch': '11'})),
      throwsA(isA<ApiException>()
          .having((e) => e.statusCode, 'statusCode', 422)
          .having((e) => e.detail, 'detail', 'q_itch must be 0-10')),
    );
  });

  test('a connection problem is a NetworkException', () async {
    final (api, _) = client((_) async => throw http.ClientException('offline'));
    await expectLater(api.myCases(), throwsA(isA<NetworkException>()));
  });

  test('GET /me/cases keeps only what a patient may see', () async {
    final (api, _) = client((_) async => json({
          'cases': [
            {
              'case_id': 'aaa111bbb222',
              'submitted_at': '2026-12-05T10:02:11+00:00',
              'status': 'reviewed',
              'reviewed_at': '2026-12-06T09:00:00+00:00',
              'answers': {'q_itch': '7', 'q_grew': 'yes', 'sex': 'female'},
              'photo_url': '/me/cases/aaa111bbb222/photo',
              // never sent to patients, and never read if it were
              'tier': 'urgent',
              'p_urgent': 0.91,
            }
          ]
        }));
    final c = (await api.myCases()).single;
    expect(c.reviewed, isTrue);
    expect(c.reviewedAt, isNotNull);
    expect(c.answers['q_itch'], '7');
    expect(c.photoUrl, '/me/cases/aaa111bbb222/photo');
  });

  test('the photo is fetched with the Bearer header; a missing one is null', () async {
    final (api, _) = client((request) async {
      expect(request.headers['Authorization'], 'Bearer token-1');
      return request.url.path.contains('missing')
          ? json({'detail': 'no photo'}, 404)
          : http.Response.bytes(tinyPng, 200, headers: {'content-type': 'image/png'});
    });
    expect(await api.casePhoto('/me/cases/abc/photo'), tinyPng);
    expect(await api.casePhoto('/me/cases/missing/photo'), isNull);
  });

  test('POST /photo-check needs no sign-in and returns the messages', () async {
    final (api, _) = client((request) async {
      expect(request.headers.containsKey('Authorization'), isFalse);
      expect(multipart(request).files.keys, ['photo']);
      return json({
        'ok': false,
        'problems': [
          {'code': 'blurry', 'message': 'The photo looks blurry.'}
        ]
      });
    });
    final check = await api.checkPhoto(tinyPng);
    expect(check.ok, isFalse);
    expect(check.problems, ['The photo looks blurry.']);
  });

  test('push, for later: POST and DELETE /me/devices', () async {
    final seen = <String>[];
    final (api, _) = client((request) async {
      seen.add('${request.method} ${request.url.path} ${request.body}');
      return json({'status': 'ok'});
    });
    await api.registerDevice('fcm-token-1234567890abcdef', platform: 'ios');
    await api.removeDevice('fcm-token-1234567890abcdef');
    expect(seen, [
      'POST /me/devices {"token":"fcm-token-1234567890abcdef","platform":"ios"}',
      'DELETE /me/devices/fcm-token-1234567890abcdef ',
    ]);
  });

  test('the Android emulator reaches this computer at 10.0.2.2', () {
    expect(hostReachableFromDevice('http://127.0.0.1:8080/', isAndroid: true), 'http://10.0.2.2:8080');
    expect(hostReachableFromDevice('http://localhost:8080', isAndroid: true), 'http://10.0.2.2:8080');
    expect(hostReachableFromDevice('http://127.0.0.1:8080', isAndroid: false), 'http://127.0.0.1:8080');
    expect(hostReachableFromDevice('https://x.run.app/', isAndroid: true), 'https://x.run.app');
  });
}
