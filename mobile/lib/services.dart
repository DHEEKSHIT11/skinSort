import 'package:flutter/widgets.dart';

import 'api/api_client.dart';
import 'auth/auth_client.dart';
import 'photo_picker.dart';
import 'push.dart';

/// Everything the screens talk to. Made once in main.dart; tests pass fakes.
class AppServices {
  AppServices({
    required this.auth,
    required this.api,
    required this.picker,
    this.push = const NoPushRegistration(),
  });

  final AuthClient auth;
  final ApiClient api;
  final PhotoPicker picker;
  final PushRegistration push;
}

class Services extends InheritedWidget {
  const Services({super.key, required this.services, required super.child});

  final AppServices services;

  static AppServices of(BuildContext context) =>
      context.dependOnInheritedWidgetOfExactType<Services>()!.services;

  @override
  bool updateShouldNotify(Services oldWidget) => services != oldWidget.services;
}
