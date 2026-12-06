import 'api/api_client.dart';

/// Push notifications ("We received your photo", "A dermatologist has reviewed your case").
///
/// Not switched on yet: firebase_messaging needs native Firebase configuration files
/// (GoogleService-Info.plist, google-services.json) that the team has not created, and pushes to
/// iPhones need the paid Apple Developer Program. The app already calls these hooks at the right
/// moments, so turning pushes on means writing one class (see README.md, "Push notifications"):
///
/// - [afterSignIn]: get the FCM token, `ApiClient.registerDevice(token, platform: ...)`
///   (POST /me/devices), and listen to `onTokenRefresh` to register again;
/// - [beforeSignOut]: `ApiClient.removeDevice(token)` (DELETE /me/devices/{token}).
abstract class PushRegistration {
  Future<void> afterSignIn(ApiClient api);
  Future<void> beforeSignOut(ApiClient api);
}

/// The current setting: no push notifications. Patients see updates in My cases.
class NoPushRegistration implements PushRegistration {
  const NoPushRegistration();

  @override
  Future<void> afterSignIn(ApiClient api) async {}

  @override
  Future<void> beforeSignOut(ApiClient api) async {}
}
