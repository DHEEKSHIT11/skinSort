import 'package:flutter/material.dart';

import 'screens/my_cases_screen.dart';
import 'screens/sign_in_screen.dart';
import 'screens/welcome_screen.dart';
import 'services.dart';
import 'theme.dart';

class SkinSortApp extends StatelessWidget {
  const SkinSortApp({super.key, required this.services});

  final AppServices services;

  @override
  Widget build(BuildContext context) {
    return Services(
      services: services,
      child: MaterialApp(
        title: 'SkinSort',
        debugShowCheckedModeBanner: false,
        theme: buildTheme(),
        // a patient who is signed in starts on My cases
        home: services.auth.current == null ? const WelcomeScreen() : const MyCasesScreen(),
      ),
    );
  }
}

/// Where the app goes, from any screen.
abstract final class Go {
  static void welcome(BuildContext context) => Navigator.of(context).pushAndRemoveUntil(
      MaterialPageRoute<void>(builder: (_) => const WelcomeScreen()), (_) => false);

  static void myCases(BuildContext context, {bool welcome = false}) => Navigator.of(context).pushAndRemoveUntil(
      MaterialPageRoute<void>(builder: (_) => MyCasesScreen(welcome: welcome)), (_) => false);

  static Future<void> signIn(BuildContext context, {bool signUp = false}) => Navigator.of(context)
      .push(MaterialPageRoute<void>(builder: (_) => SignInScreen(startOnSignUp: signUp)));

  /// The session ended (e.g. the password was changed elsewhere): start again from sign-in.
  static void signInAgain(BuildContext context) => Navigator.of(context).pushAndRemoveUntil(
      MaterialPageRoute<void>(
          builder: (_) => const SignInScreen(notice: 'You have been signed out. Please sign in again.')),
      (_) => false);

  /// Sign in again on top of the current screen and come back to it (its state is kept).
  /// True when the patient signed in.
  static Future<bool> signInAndReturn(BuildContext context) async {
    final ok = await Navigator.of(context).push<bool>(MaterialPageRoute(
      fullscreenDialog: true,
      builder: (_) => const SignInScreen(
          returnWhenDone: true, notice: 'You were signed out, so nothing was sent. Please sign in again.'),
    ));
    return ok ?? false;
  }
}

/// A short message at the bottom of the screen.
void toast(BuildContext context, String message) {
  ScaffoldMessenger.of(context)
    ..hideCurrentSnackBar()
    ..showSnackBar(SnackBar(content: Text(message), margin: const EdgeInsets.fromLTRB(16, 0, 16, 16)));
}