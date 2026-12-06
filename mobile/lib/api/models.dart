import 'dart:typed_data';

/// GET /me and POST /me.
class Me {
  const Me({
    required this.uid,
    required this.role,
    required this.email,
    required this.emailVerified,
    required this.name,
    required this.registered,
  });

  final String uid;
  final String role;
  final String? email;
  final bool emailVerified;
  final String? name;
  final bool registered;

  bool get isDoctor => role == 'doctor';

  factory Me.fromJson(Map<String, dynamic> json) => Me(
        uid: (json['uid'] ?? '') as String,
        role: (json['role'] ?? 'patient') as String,
        email: json['email'] as String?,
        emailVerified: json['email_verified'] == true,
        name: json['name'] as String?,
        registered: json['registered'] == true,
      );
}

/// One of the patient's cases (GET /me/cases).
///
/// Only what a patient may see: the status, the times, the answers and the photo. Nothing else is
/// read from the response, so a tier, a score or a place in the queue could never be shown even if
/// the server sent one.
class PatientCase {
  const PatientCase({
    required this.caseId,
    required this.submittedAt,
    required this.reviewed,
    required this.reviewedAt,
    required this.answers,
    required this.photoUrl,
    this.consentTraining = false,
  });

  final String caseId;
  final DateTime submittedAt;

  /// false: waiting for a dermatologist; true: a dermatologist has reviewed it.
  final bool reviewed;
  final DateTime? reviewedAt;
  final Map<String, String> answers;
  final String photoUrl;

  /// The patient allows this case (photo and answers, without name or e-mail) to be used to
  /// train the model once it has been reviewed. Off unless they opted in; changeable at any time.
  final bool consentTraining;

  factory PatientCase.fromJson(Map<String, dynamic> json) {
    final caseId = json['case_id'] as String;
    final answers = <String, String>{};
    final raw = json['answers'];
    if (raw is Map) {
      raw.forEach((key, value) {
        if (value != null && '$value'.isNotEmpty) answers['$key'] = '$value';
      });
    }
    return PatientCase(
      caseId: caseId,
      submittedAt: DateTime.parse(json['submitted_at'] as String).toLocal(),
      reviewed: json['status'] == 'reviewed',
      reviewedAt: json['reviewed_at'] == null ? null : DateTime.tryParse(json['reviewed_at'] as String)?.toLocal(),
      answers: answers,
      photoUrl: (json['photo_url'] ?? '/me/cases/$caseId/photo') as String,
      consentTraining: json['consent_training'] == true,
    );
  }
}

/// POST /photo-check: is the photo clear enough? [problems] are messages to show as written.
class PhotoCheck {
  const PhotoCheck({required this.ok, required this.problems});

  final bool ok;
  final List<String> problems;

  factory PhotoCheck.fromJson(Map<String, dynamic> json) => PhotoCheck(
        ok: json['ok'] == true,
        problems: [
          for (final p in (json['problems'] as List? ?? const []))
            if (p is Map && p['message'] != null) '${p['message']}',
        ],
      );
}

/// A case ready to send (POST /cases). Every answer is a string; empty means "not sure" / not given.
class CaseDraft {
  const CaseDraft({
    required this.photo,
    required this.filename,
    required this.answers,
    this.sex = '',
    this.age = '',
    this.consentTraining = false,
  });

  final Uint8List photo;
  final String filename;

  /// q_itch, q_hurt: "0".."10"; q_grew, q_changed, q_bleed, q_elevation: "yes" / "no"; or "".
  final Map<String, String> answers;
  final String sex;
  final String age;

  /// The optional "help improve SkinSort" box on the review step. Unticked by default.
  final bool consentTraining;

  static const answerFields = ['q_itch', 'q_grew', 'q_hurt', 'q_changed', 'q_bleed', 'q_elevation'];

  /// The multipart form fields, as the website sends them. `consent_training=yes` only when the
  /// patient ticked the box; otherwise the field is left out (the server reads that as no).
  Map<String, String> get fields => {
        for (final name in answerFields) name: answers[name] ?? '',
        'sex': sex,
        'age': age.trim(),
        if (consentTraining) 'consent_training': 'yes',
      };
}
