// End to end on a simulator or emulator, against a real SkinSort server and Firebase
// Authentication: create an account, send a case, see it in My cases, sign out and in again.
//
// It creates a real account and a real case, so point it at a scratch server. See README.md
// ("End-to-end test") for the command. The photos come from files on the computer running the
// simulator (the native photo picker cannot be driven from a Flutter test).
//
// The test prints `E2E_SHOT:<name>` when a screen is ready, and waits a moment, so a script on the
// computer can take a screenshot (xcrun simctl io booted screenshot). With E2E_REVIEW=true it also
// prints `E2E_DECIDE:<case id>` and waits for a dermatologist decision to show as "Reviewed".
// With E2E_CONSENT=true it ticks the training consent, then taps "Stop using it" in My cases and
// prints `E2E_CONSENT_OFF:<case id>`.
import 'dart:io';

import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:integration_test/integration_test.dart';
import 'package:shared_preferences/shared_preferences.dart';
import 'package:skinsort_patient/api/api_client.dart';
import 'package:skinsort_patient/app.dart';
import 'package:skinsort_patient/auth/auth_client.dart';
import 'package:skinsort_patient/auth/session.dart';
import 'package:skinsort_patient/config.dart';
import 'package:skinsort_patient/photo_picker.dart';
import 'package:skinsort_patient/services.dart';

const email = String.fromEnvironment('E2E_EMAIL');
const password = String.fromEnvironment('E2E_PASSWORD');
const name = String.fromEnvironment('E2E_NAME', defaultValue: 'Flutter Test');
const photoPath = String.fromEnvironment('E2E_PHOTO');
const blurryPath = String.fromEnvironment('E2E_PHOTO_BLURRY');
const review = bool.fromEnvironment('E2E_REVIEW');

/// Also tick "help improve SkinSort" on the review step, then withdraw it in My cases
/// (needs a server with POST /me/cases/{id}/consent).
const consent = bool.fromEnvironment('E2E_CONSENT');

/// Hands the form photos from files, in turn (the last one again once they run out).
class FilePhotoPicker implements PhotoPicker {
  FilePhotoPicker(this.paths);

  final List<String> paths;
  int _next = 0;

  @override
  Future<PickedPhoto?> pick({required bool camera}) async {
    final path = paths[_next < paths.length ? _next++ : paths.length - 1];
    return PickedPhoto(await File(path).readAsBytes(), path.split('/').last);
  }
}

void main() {
  IntegrationTestWidgetsFlutterBinding.ensureInitialized();

  Future<void> wait(WidgetTester tester, int ms) async {
    final end = DateTime.now().add(Duration(milliseconds: ms));
    while (DateTime.now().isBefore(end)) {
      await tester.pump(const Duration(milliseconds: 50));
    }
  }

  Future<void> waitFor(WidgetTester tester, Finder finder, {int seconds = 100}) async {
    final end = DateTime.now().add(Duration(seconds: seconds));
    while (finder.evaluate().isEmpty) {
      if (DateTime.now().isAfter(end)) {
        // ignore: avoid_print
        print('E2E_SHOT:zz-timeout');
        await wait(tester, 3000);
        throw TestFailure('Timed out waiting for $finder');
      }
      await tester.pump(const Duration(milliseconds: 200));
    }
    await wait(tester, 300);
  }

  Future<void> shot(WidgetTester tester, String name) async {
    await wait(tester, 1000);
    // ignore: avoid_print
    print('E2E_SHOT:$name');
    await wait(tester, 2500);
  }

  Future<void> tap(WidgetTester tester, Finder finder) async {
    await tester.ensureVisible(finder);
    await wait(tester, 300);
    await tester.tap(finder);
    await wait(tester, 400);
  }

  // also widgets scrolled out of view (tap() scrolls to them first)
  Finder key(String k) => find.byKey(Key(k), skipOffstage: false);
  Finder inside(String k, String text) =>
      find.descendant(of: find.byKey(Key(k)), matching: find.text(text), skipOffstage: false);

  testWidgets('sign up, send a case, follow it in My cases', (tester) async {
    expect(email, isNotEmpty, reason: 'pass --dart-define=E2E_EMAIL=...');
    final prefs = await SharedPreferences.getInstance();
    await prefs.clear();
    final config = AppConfig.fromEnvironment();
    final auth = AuthClient(apiKey: config.firebaseApiKey, store: PrefsSessionStore(prefs));
    final api = ApiClient(baseUrl: config.apiBase, auth: auth);
    final picker = FilePhotoPicker([if (blurryPath.isNotEmpty) blurryPath, photoPath]);
    await tester.pumpWidget(SkinSortApp(services: AppServices(auth: auth, api: api, picker: picker)));

    // welcome
    await waitFor(tester, find.text('How it works'));
    await shot(tester, '01-welcome');

    // create an account
    await tap(tester, key('welcome-create'));
    await waitFor(tester, find.text('Create your free account'));
    await tester.enterText(find.byKey(const Key('name')), name);
    await tester.enterText(find.byKey(const Key('email')), email);
    await tester.enterText(find.byKey(const Key('password')), password);
    FocusManager.instance.primaryFocus?.unfocus();
    await shot(tester, '02-create-account');
    await tap(tester, key('auth-submit'));
    await waitFor(tester, find.text('My cases'), seconds: 120);
    expect(find.text('Your account is ready. Photos you send will appear here.'), findsOneWidget);
    await waitFor(tester, find.byKey(const Key('empty-send')));
    await waitFor(tester, find.byKey(const Key('verify-banner')));
    await shot(tester, '03-my-cases-empty');

    // send a photo: first a blurry one, to see the photo check, then the real one
    await tap(tester, key('empty-send'));
    await waitFor(tester, find.text('Send a photo of your skin concern'));
    await shot(tester, '04-send-form');
    await tap(tester, key('choose-photo'));
    if (blurryPath.isNotEmpty) {
      await waitFor(tester, find.text('Please retake the photo if you can:'));
      await shot(tester, '05-photo-check-problems');
      await tap(tester, key('retake'));
      await tap(tester, key('choose-photo'));
    }
    await waitFor(tester, find.text('The photo looks clear.'));
    await shot(tester, '06-photo-check-ok');

    // the six questions, sex and age
    await tap(tester, inside('q-q_itch', '6'));
    await tap(tester, inside('q-q_grew', 'Yes'));
    await tap(tester, inside('q-q_hurt', '2'));
    await tap(tester, inside('q-q_changed', 'No'));
    await tap(tester, inside('q-q_elevation', 'Yes'));
    expect(find.text('5 of 6 answered. “Not sure” is always fine.'), findsOneWidget);
    await shot(tester, '07-questions');
    await tap(tester, inside('sex', 'Female'));
    await tester.ensureVisible(key('age'));
    await wait(tester, 300);
    await tester.enterText(key('age'), '45');
    await tester.testTextInput.receiveAction(TextInputAction.done);
    await wait(tester, 500);
    await shot(tester, '08-about-you');

    // review, then send
    await tap(tester, key('review'));
    await waitFor(tester, find.text('Send to a dermatologist'));
    expect(find.text('6 out of 10'), findsOneWidget);
    expect(find.text('45 years'), findsOneWidget);
    await shot(tester, '09-review');
    if (consent) {
      await tap(tester, key('consent-training'));
      await shot(tester, '09b-review-consent-ticked');
    }
    await tap(tester, key('send'));
    await waitFor(tester, find.byKey(const Key('reference')), seconds: 150);
    final caseId = tester.widget<Text>(find.byKey(const Key('reference'))).data!;
    // ignore: avoid_print
    print('E2E_CASE_ID:$caseId');
    await shot(tester, '10-done');

    // it is in My cases, waiting, with its answers; never a tier or a score
    await tap(tester, key('go-my-cases'));
    await waitFor(tester, find.text('Ref $caseId'));
    expect(find.text('Waiting for a dermatologist'), findsOneWidget);
    expect(find.textContaining('Itch: 6/10'), findsOneWidget);
    for (final word in ['urgent', 'Urgent', 'priority', 'Priority', 'routine', 'Routine', 'score']) {
      expect(find.textContaining(word), findsNothing, reason: 'a patient must never see "$word"');
    }
    await wait(tester, 1500); // the photo loads
    await shot(tester, '11-my-cases-waiting');

    if (consent) {
      const onText = 'You allow this case to be used to improve SkinSort (without your name or e-mail).';
      const offText = 'This case is not used to improve SkinSort.';
      final text = key('consent-text-$caseId');
      expect(tester.widget<Text>(text).data, onText);
      await tester.ensureVisible(text);
      await wait(tester, 300);
      await shot(tester, '11b-card-consent-on');
      await tap(tester, key('consent-toggle-$caseId'));
      await waitFor(tester, find.text(offText));
      expect(find.text('Allow it'), findsOneWidget);
      await shot(tester, '11c-card-consent-off');
      // ignore: avoid_print
      print('E2E_CONSENT_OFF:$caseId');
    }

    if (review) {
      // the host checks the doctor's queue and records a decision, then the patient refreshes
      // ignore: avoid_print
      print('E2E_DECIDE:$caseId');
      await wait(tester, 6000);
      await tester.fling(find.byType(CustomScrollView), const Offset(0, 400), 1200);
      await waitFor(tester, find.text('Reviewed'), seconds: 60);
      await wait(tester, 1500);
      await shot(tester, '12-my-cases-reviewed');
    }

    // sign out, then sign in again: the case is still there
    await tap(tester, key('account'));
    await waitFor(tester, find.byKey(const Key('sign-out')));
    await shot(tester, '13-account-sheet');
    await tap(tester, key('sign-out'));
    await waitFor(tester, find.byKey(const Key('welcome-signin')));
    await tap(tester, key('welcome-signin'));
    await waitFor(tester, find.text('Welcome back'));
    await tester.enterText(find.byKey(const Key('email')), email);
    await tester.enterText(find.byKey(const Key('password')), 'not-the-password');
    await tap(tester, key('auth-submit'));
    await waitFor(tester, find.text('Wrong email or password.'));
    await shot(tester, '14-sign-in-wrong-password');
    await tester.enterText(find.byKey(const Key('password')), password);
    await tap(tester, key('auth-submit'));
    await waitFor(tester, find.text('Ref $caseId'), seconds: 120);
    expect(auth.current, isNotNull);
    await auth.signOut();
  });
}
