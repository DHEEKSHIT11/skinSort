/// The six questions about the spot, the same as the website form (src/serving/answers.py).
///
/// Itch and pain are on the 0-10 rating scale; the others are yes / no. An empty answer means
/// "not sure", which is always fine.
enum QuestionKind { scale, yesNo }

class Question {
  const Question(this.field, this.text, this.short, this.kind);

  final String field;
  final String text;

  /// The label in My cases, e.g. "Itch: 7/10".
  final String short;
  final QuestionKind kind;
}

const questions = [
  Question('q_itch', 'How itchy is it?', 'Itch', QuestionKind.scale),
  Question('q_grew', 'Has it grown?', 'Grown', QuestionKind.yesNo),
  Question('q_hurt', 'How much does it hurt?', 'Pain', QuestionKind.scale),
  Question('q_changed', 'Has its colour or shape changed?', 'Changed', QuestionKind.yesNo),
  Question('q_bleed', 'Has it bled?', 'Bled', QuestionKind.yesNo),
  Question('q_elevation', 'Is it raised above the skin?', 'Raised', QuestionKind.yesNo),
];

final _number = RegExp(r'^[0-9]+$');

/// "7 out of 10", "Yes", "No" or "Not sure", for the review step.
String answerText(String? value) {
  final v = value ?? '';
  if (_number.hasMatch(v)) return '$v out of 10';
  return v == 'yes' ? 'Yes' : v == 'no' ? 'No' : 'Not sure';
}

/// "7/10", "yes" or "no", for My cases (as the website shows them).
String shortAnswer(String value) => _number.hasMatch(value) ? '$value/10' : value;

const sexChoices = [('', 'Prefer not to say'), ('female', 'Female'), ('male', 'Male')];

String sexText(String value) => value == 'female' ? 'Female' : value == 'male' ? 'Male' : 'Not given';
