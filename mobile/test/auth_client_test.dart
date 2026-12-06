import 'dart:convert';

import 'package:flutter_test/flutter_test.dart';
import 'package:http/http.dart' as http;
import 'package:http/testing.dart';
import 'package:skinsort_patient/auth/auth_client.dart';
import 'package:skinsort_patient/auth/session.dart';

import 'helpers.dart';

void main() {
  late DateTime now;
  DateTime clock() => now;

  setUp(() => now = DateTime(2026, 12, 5, 10));

  Map<String, dynamic> signInBody({String token = 'id-1'}) => {
        'idToken': token,
        'refreshToken': 'refresh-1',
        'localId': 'uid-1',
        'email': 'asha@example.com',
        'expiresIn': '3600',
      };

  group('sign-in', () {
    test('signs in with Firebase REST and keeps the session', () async {
      late http.Request sent;
      final store = MemorySessionStore();
      final auth = AuthClient(
        apiKey: 'test-key',
        store: store,
        clock: clock,
        httpClient: MockClient((request) async {
          sent = request;
          return json(signInBody());
        }),
      );

      final session = await auth.signIn('asha@example.com', 'secret-pass');

      expect(sent.url.toString(),
          'https://identitytoolkit.googleapis.com/v1/accounts:signInWithPassword?key=test-key');
      expect(jsonDecode(sent.body),
          {'email': 'asha@example.com', 'password': 'secret-pass', 'returnSecureToken': true});
      expect(session.idToken, 'id-1');
      expect(store.read()!.refreshToken, 'refresh-1');
      // renewed a minute before Firebase's one hour is up
      expect(store.read()!.expiresAt, now.add(const Duration(minutes: 59)));
      expect(await auth.idToken(), 'id-1');
    });

    test('signs up with accounts:signUp', () async {
      late Uri url;
      final auth = AuthClient(
        apiKey: 'test-key',
        store: MemorySessionStore(),
        httpClient: MockClient((request) async {
          url = request.url;
          return json(signInBody());
        }),
      );
      await auth.signUp('asha@example.com', 'secret-pass');
      expect(url.path, '/v1/accounts:signUp');
    });

    test('turns Firebase error codes into words a patient can act on', () async {
      Future<String> messageFor(String firebaseMessage) async {
        final auth = AuthClient(
          apiKey: 'test-key',
          store: MemorySessionStore(),
          httpClient: MockClient((_) async => json({
                'error': {'code': 400, 'message': firebaseMessage}
              }, 400)),
        );
        try {
          await auth.signIn('a@example.com', 'x');
        } on AuthException catch (e) {
          return e.message;
        }
        return 'no error';
      }

      expect(await messageFor('INVALID_LOGIN_CREDENTIALS'), 'Wrong email or password.');
      expect(await messageFor('EMAIL_EXISTS'), 'An account with this email already exists. Sign in instead.');
      expect(await messageFor('WEAK_PASSWORD : Password should be at least 6 characters'),
          'Choose a password of at least 8 characters.');
      expect(await messageFor('TOO_MANY_ATTEMPTS_TRY_LATER : Too many unsuccessful login attempts.'),
          'Too many attempts. Wait a few minutes and try again.');
      expect(await messageFor('SOMETHING_NEW'), 'Something went wrong. Please try again.');
    });

    test('a connection problem is NETWORK, not a crash', () async {
      final auth = AuthClient(
        apiKey: 'test-key',
        store: MemorySessionStore(),
        httpClient: MockClient((_) async => throw http.ClientException('offline')),
      );
      expect(() => auth.signIn('a@example.com', 'x'),
          throwsA(isA<AuthException>().having((e) => e.code, 'code', 'NETWORK')));
    });

    test('without an API key, sign-in is not set up', () async {
      final auth = AuthClient(apiKey: '', store: MemorySessionStore(), httpClient: MockClient((_) async => json({})));
      expect(auth.enabled, isFalse);
      expect(() => auth.signIn('a@example.com', 'x'),
          throwsA(isA<AuthException>().having((e) => e.code, 'code', 'NOT_SET_UP')));
    });

    test('password reset and "send it again" use sendOobCode', () async {
      final bodies = <Map<String, dynamic>>[];
      final auth = AuthClient(
        apiKey: 'test-key',
        store: MemorySessionStore(freshSession(token: 'id-9')),
        httpClient: MockClient((request) async {
          expect(request.url.path, '/v1/accounts:sendOobCode');
          bodies.add(jsonDecode(request.body) as Map<String, dynamic>);
          return json({'email': 'asha@example.com'});
        }),
      );
      await auth.sendPasswordReset('asha@example.com');
      await auth.resendVerification();
      expect(bodies, [
        {'requestType': 'PASSWORD_RESET', 'email': 'asha@example.com'},
        {'requestType': 'VERIFY_EMAIL', 'idToken': 'id-9'},
      ]);
    });
  });

  group('token refresh', () {
    Session expiredSession() => Session(
          idToken: 'old',
          refreshToken: 'refresh-1',
          uid: 'uid-1',
          email: 'asha@example.com',
          expiresAt: now.subtract(const Duration(seconds: 1)),
        );

    test('renews an expired ID token with securetoken', () async {
      final requests = <http.Request>[];
      final store = MemorySessionStore(expiredSession());
      final auth = AuthClient(
        apiKey: 'test-key',
        store: store,
        clock: clock,
        httpClient: MockClient((request) async {
          requests.add(request);
          return json({'id_token': 'new', 'refresh_token': 'refresh-2', 'user_id': 'uid-1', 'expires_in': '3600'});
        }),
      );

      expect(await auth.idToken(), 'new');
      expect(requests.single.url.toString(), 'https://securetoken.googleapis.com/v1/token?key=test-key');
      expect(requests.single.bodyFields, {'grant_type': 'refresh_token', 'refresh_token': 'refresh-1'});
      expect(store.read()!.refreshToken, 'refresh-2');
      expect(store.read()!.email, 'asha@example.com');
      // fresh now: no second request
      expect(await auth.idToken(), 'new');
      expect(requests, hasLength(1));
    });

    test('several requests at once renew the token only once', () async {
      var refreshes = 0;
      final auth = AuthClient(
        apiKey: 'test-key',
        store: MemorySessionStore(expiredSession()),
        clock: clock,
        httpClient: MockClient((request) async {
          refreshes++;
          await Future<void>.delayed(const Duration(milliseconds: 10));
          return json({'id_token': 'new', 'refresh_token': 'r2', 'user_id': 'uid-1', 'expires_in': '3600'});
        }),
      );
      final tokens = await Future.wait([auth.idToken(), auth.idToken(), auth.idToken()]);
      expect(tokens, ['new', 'new', 'new']);
      expect(refreshes, 1);
    });

    test('a refused refresh token ends the session', () async {
      final store = MemorySessionStore(expiredSession());
      final auth = AuthClient(
        apiKey: 'test-key',
        store: store,
        clock: clock,
        httpClient: MockClient((_) async => json({
              'error': {'message': 'TOKEN_EXPIRED'}
            }, 400)),
      );
      await expectLater(auth.idToken(), throwsA(isA<AuthException>().having((e) => e.signedOut, 'signedOut', true)));
      expect(store.read(), isNull);
    });

    test('no session, no token', () async {
      final auth = AuthClient(apiKey: 'k', store: MemorySessionStore(), httpClient: MockClient((_) async => json({})));
      expect(await auth.idToken(), isNull);
    });
  });

  test('the session survives a restart (shared_preferences format)', () {
    final session = freshSession();
    final restored = Session.fromJson(jsonDecode(jsonEncode(session.toJson())));
    expect(restored!.idToken, session.idToken);
    expect(restored.expiresAt.millisecondsSinceEpoch, session.expiresAt.millisecondsSinceEpoch);
    expect(Session.fromJson({'idToken': 'x'}), isNull);
  });
}
