import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:http/http.dart' as http;
import 'package:http/testing.dart';
import 'package:skinsort_patient/screens/my_cases_screen.dart';
import 'package:skinsort_patient/screens/send_photo_screen.dart';
import 'package:skinsort_patient/widgets/answers.dart';

import 'helpers.dart';

Finder inside(String key, String text) =>
    find.descendant(of: find.byKey(Key(key)), matching: find.text(text), skipOffstage: false);

/// A widget by key, also when it is scrolled out of view.
Finder byKey(String key) => find.byKey(Key(key), skipOffstage: false);

Future<void> tapOn(WidgetTester tester, Finder finder) async {
  await tester.ensureVisible(finder);
  await tester.pump();
  await tester.tap(finder);
  await settle(tester, 300);
}

void main() {
  group('questions form', () {
    testWidgets('answers itch and pain on 0-10, the others yes / no / not sure', (tester) async {
      phoneScreen(tester);
      final answers = <String, String>{};
      await tester.pumpWidget(MaterialApp(
        home: Scaffold(
          body: SingleChildScrollView(
            child: StatefulBuilder(
              builder: (context, setState) => QuestionsPanel(
                answers: answers,
                onChanged: (field, value) => setState(() => answers[field] = value),
              ),
            ),
          ),
        ),
      ));

      expect(find.text('0 of 6 answered. “Not sure” is always fine.'), findsOneWidget);
      expect(find.text('How itchy is it?'), findsOneWidget);
      expect(find.text('Is it raised above the skin?'), findsOneWidget);

      await tapOn(tester, inside('q-q_itch', '7'));
      await tapOn(tester, inside('q-q_grew', 'Yes'));
      await tapOn(tester, inside('q-q_hurt', '0'));
      await tapOn(tester, inside('q-q_bleed', 'No'));
      expect(answers, {'q_itch': '7', 'q_grew': 'yes', 'q_hurt': '0', 'q_bleed': 'no'});
      expect(find.text('4 of 6 answered. “Not sure” is always fine.'), findsOneWidget);

      // "Not sure" clears an answer again
      await tapOn(tester, inside('q-q_grew', 'Not sure'));
      expect(answers['q_grew'], '');
      expect(find.text('3 of 6 answered. “Not sure” is always fine.'), findsOneWidget);
    });
  });

  group('send a photo', () {
    testWidgets('photo check, questions, review, send: the case and its reference', (tester) async {
      phoneScreen(tester);
      http.Request? sentCase;
      var checks = 0;
      final picker = FakePicker();
      final services = testServices(
        picker: picker,
        MockClient((request) async {
          if (request.url.path == '/photo-check') {
            checks++;
            // the first photo is blurry, the second is fine
            return checks == 1
                ? json({
                    'ok': false,
                    'problems': [
                      {'code': 'blurry', 'message': 'The photo looks blurry.'}
                    ]
                  })
                : json({'ok': true, 'problems': []});
          }
          if (request.url.path == '/cases') {
            sentCase = request;
            return json({'case_id': '3c147f88fcab', 'status': 'received'}, 201);
          }
          return json({'detail': 'not found'}, 404);
        }),
      );
      await tester.pumpWidget(testApp(services, const SendPhotoScreen()));
      await settle(tester);

      // nothing can be reviewed without a photo
      expect(tester.widget<FilledButton>(find.descendant(of: find.byKey(const Key('review')), matching: find.byType(FilledButton))).onPressed, isNull);
      expect(find.text('Add a photo to continue.'), findsOneWidget);

      await tapOn(tester, byKey('choose-photo'));
      await settle(tester);
      expect(find.text('Please retake the photo if you can:'), findsOneWidget);
      expect(find.text('The photo looks blurry.'), findsOneWidget);
      expect(find.text('Send this photo anyway'), findsOneWidget);

      // use a different photo: back to the picker, and this one is clear
      await tapOn(tester, byKey('retake'));
      expect(find.byKey(const Key('choose-photo')), findsOneWidget);
      await tapOn(tester, byKey('choose-photo'));
      await settle(tester);
      expect(find.text('The photo looks clear.'), findsOneWidget);
      expect(picker.picks, 2);

      await tapOn(tester, inside('q-q_itch', '6'));
      await tapOn(tester, inside('q-q_grew', 'Yes'));
      await tapOn(tester, inside('q-q_elevation', 'No'));
      await tapOn(tester, inside('sex', 'Female'));
      await tester.ensureVisible(byKey('age'));
      await tester.enterText(byKey('age'), '45');
      await settle(tester, 200);

      await tapOn(tester, byKey('review'));
      await settle(tester);
      expect(find.text('6 out of 10'), findsOneWidget);
      expect(find.text('Female'), findsOneWidget);
      expect(find.text('45 years'), findsOneWidget);

      await tapOn(tester, byKey('send'));
      await settle(tester);
      expect(find.text('Thank you, your photo was received'), findsOneWidget);
      expect(find.text('3c147f88fcab'), findsOneWidget);
      expect(find.textContaining('contact your doctor or emergency services', skipOffstage: false), findsOneWidget);

      final parts = multipart(sentCase!);
      expect(parts.fields, {
        'q_itch': '6',
        'q_grew': 'yes',
        'q_hurt': '',
        'q_changed': '',
        'q_bleed': '',
        'q_elevation': 'no',
        'sex': 'female',
        'age': '45',
      });
      expect(sentCase!.headers['Authorization'], 'Bearer token-1');
    });

    testWidgets('an age out of range is caught before review', (tester) async {
      phoneScreen(tester);
      final services = testServices(MockClient((_) async => json({'ok': true, 'problems': []})));
      await tester.pumpWidget(testApp(services, const SendPhotoScreen()));
      await settle(tester);
      await tapOn(tester, byKey('choose-photo'));
      await settle(tester);
      await tester.scrollUntilVisible(find.byKey(const Key('age')), 300,
          scrollable: find.byType(Scrollable).first);
      await tester.enterText(byKey('age'), '150');
      await tapOn(tester, byKey('review'));
      expect(find.text('Please enter an age between 0 and 120, or leave it empty.', skipOffstage: false),
          findsOneWidget);
      expect(find.text('Send to a dermatologist'), findsNothing);
    });

    testWidgets('signed out while sending: nothing was sent, sign in again', (tester) async {
      phoneScreen(tester);
      final services = testServices(MockClient((request) async {
        if (request.url.path == '/photo-check') return json({'ok': true, 'problems': []});
        if (request.url.host == 'securetoken.googleapis.com') {
          return json({'id_token': 'token-2', 'refresh_token': 'r2', 'user_id': 'uid-1', 'expires_in': '3600'});
        }
        return json({'detail': 'your sign-in has expired'}, 401);
      }));
      await tester.pumpWidget(testApp(services, const SendPhotoScreen()));
      await settle(tester);
      await tapOn(tester, byKey('choose-photo'));
      await settle(tester);
      await tapOn(tester, byKey('review'));
      await settle(tester);
      await tapOn(tester, byKey('send'));
      await settle(tester);

      expect(find.text('You were signed out, so nothing was sent. Please sign in again, then send it.'),
          findsOneWidget);
      expect(find.text('Sign in again'), findsOneWidget);
      expect(find.text('Thank you, your photo was received'), findsNothing);
      expect(services.auth.current, isNull);
    });
  });

  group('My cases', () {
    http.Response casesWithTiers() => json({
          'cases': [
            {
              'case_id': 'aaa111bbb222',
              'submitted_at': '2026-12-05T10:02:11+00:00',
              'status': 'waiting',
              'reviewed_at': null,
              'answers': {'q_itch': '7', 'q_grew': 'yes', 'sex': 'female', 'age': '34'},
              'photo_url': '/me/cases/aaa111bbb222/photo',
              // even if a server sent these, the app must never show them
              'tier': 'urgent',
              'p_urgent': 0.9137,
              'score': 12.5,
              'position': 1,
            },
            {
              'case_id': 'ccc333ddd444',
              'submitted_at': '2026-12-01T08:00:00+00:00',
              'status': 'reviewed',
              'reviewed_at': '2026-12-02T09:30:00+00:00',
              'answers': {'q_hurt': '3'},
              'photo_url': '/me/cases/ccc333ddd444/photo',
              'tier': 'routine',
              'final_tier': 'priority',
            },
          ]
        });

    testWidgets('shows status, times, reference and answers, never a tier or score', (tester) async {
      phoneScreen(tester);
      final services = testServices(MockClient((request) async {
        switch (request.url.path) {
          case '/me':
            return json({
              'uid': 'uid-1',
              'role': 'patient',
              'email': 'asha@example.com',
              'email_verified': false,
              'name': 'Asha',
              'registered': true,
            });
          case '/me/cases':
            return casesWithTiers();
          default:
            return http.Response.bytes(tinyPng, 200, headers: {'content-type': 'image/png'});
        }
      }));
      await tester.pumpWidget(testApp(services, const MyCasesScreen()));
      await settle(tester, 1000);

      expect(find.text('Waiting for a dermatologist'), findsOneWidget);
      expect(find.text('Reviewed'), findsOneWidget);
      expect(find.text('Ref aaa111bbb222'), findsOneWidget);
      expect(find.text('Ref ccc333ddd444'), findsOneWidget);
      expect(find.textContaining('Itch'), findsOneWidget);
      expect(find.textContaining('7/10'), findsOneWidget);
      expect(find.textContaining('Pain'), findsOneWidget);
      expect(find.textContaining('Reviewed 2 Dec 2026'), findsOneWidget);
      expect(find.byKey(const Key('verify-banner')), findsOneWidget);
      expect(find.textContaining('contact your doctor or emergency services', skipOffstage: false), findsOneWidget);

      // nothing on screen gives away the model's tier, its score or a place in the queue
      final shown = tester.widgetList<Text>(find.byType(Text)).map((t) => t.data ?? t.textSpan?.toPlainText() ?? '');
      final richShown = tester.widgetList<RichText>(find.byType(RichText)).map((t) => t.text.toPlainText());
      for (final text in [...shown, ...richShown]) {
        final lower = text.toLowerCase();
        for (final word in ['urgent', 'priority', 'routine', 'tier', 'score', '0.91', '12.5', 'position']) {
          expect(lower.contains(word), isFalse, reason: '"$text" shows "$word"');
        }
      }
    });

    testWidgets('empty: says so and offers to send a photo', (tester) async {
      phoneScreen(tester);
      final services = testServices(MockClient((request) async => request.url.path == '/me'
          ? json({'uid': 'uid-1', 'role': 'patient', 'email': 'a@example.com', 'email_verified': true, 'registered': true})
          : json({'cases': []})));
      await tester.pumpWidget(testApp(services, const MyCasesScreen()));
      await settle(tester, 1000);
      expect(find.text('You have not sent a photo yet.'), findsOneWidget);
      expect(find.byKey(const Key('empty-send')), findsOneWidget);
      expect(find.byKey(const Key('verify-banner')), findsNothing);
    });
  });
}
