import 'package:flutter/material.dart';
import 'package:flutter/services.dart';

import '../questions.dart';
import '../theme.dart';

/// A row of pill choices (the website's `.segmented`). The empty value ("Not sure", "Prefer not to
/// say") is the quiet default; a real answer lights up teal.
class ChoicePills extends StatelessWidget {
  const ChoicePills({
    super.key,
    required this.options,
    required this.value,
    required this.onChanged,
    required this.semanticGroup,
    this.equalWidths = true,
  });

  final List<(String, String)> options;
  final String value;
  final ValueChanged<String> onChanged;

  /// The question, read out by screen readers with each choice.
  final String semanticGroup;
  final bool equalWidths;

  @override
  Widget build(BuildContext context) {
    return Container(
      padding: const EdgeInsets.all(3),
      decoration: BoxDecoration(
        color: Colors.white,
        borderRadius: BorderRadius.circular(999),
        border: Border.all(color: SkinColors.lineStrong),
      ),
      child: Row(
        children: [
          for (final (optionValue, label) in options)
            Expanded(
              flex: equalWidths ? 1 : label.length + 6,
              child: _Pill(
                label: label,
                semanticLabel: '$semanticGroup: $label',
                selected: value == optionValue,
                quiet: optionValue.isEmpty,
                onTap: () {
                  if (value != optionValue) HapticFeedback.selectionClick();
                  onChanged(optionValue);
                },
              ),
            ),
        ],
      ),
    );
  }
}

class _Pill extends StatelessWidget {
  const _Pill({required this.label, required this.semanticLabel, required this.selected, required this.quiet, required this.onTap});

  final String label;
  final String semanticLabel;
  final bool selected;
  final bool quiet;
  final VoidCallback onTap;

  @override
  Widget build(BuildContext context) {
    final lit = selected && !quiet;
    return Semantics(
      button: true,
      selected: selected,
      inMutuallyExclusiveGroup: true,
      label: semanticLabel,
      excludeSemantics: true,
      child: GestureDetector(
        behavior: HitTestBehavior.opaque,
        onTap: onTap,
        child: AnimatedContainer(
          duration: const Duration(milliseconds: 180),
          curve: Curves.easeOut,
          height: 42,
          alignment: Alignment.center,
          padding: const EdgeInsets.symmetric(horizontal: 8),
          decoration: BoxDecoration(
            color: lit ? SkinColors.primary : selected ? SkinColors.accentSoft : Colors.transparent,
            borderRadius: BorderRadius.circular(999),
            boxShadow: lit ? glow(SkinColors.primary, y: 8, blur: 18, spread: -9) : const [],
          ),
          child: AnimatedScale(
            scale: lit ? 1.0 : 0.97,
            duration: const Duration(milliseconds: 220),
            curve: Curves.easeOutBack,
            child: Text(
              label,
              maxLines: 1,
              overflow: TextOverflow.fade,
              softWrap: false,
              style: TextStyle(
                fontSize: 15,
                fontWeight: FontWeight.w600,
                color: lit ? Colors.white : selected ? SkinColors.ink : SkinColors.muted,
              ),
            ),
          ),
        ),
      ),
    );
  }
}

/// The 0-10 rating scale: tap a number or slide along the track.
class ScaleTrack extends StatelessWidget {
  const ScaleTrack({super.key, required this.value, required this.onChanged, required this.semanticGroup});

  /// "" (not sure) or "0".."10".
  final String value;
  final ValueChanged<String> onChanged;
  final String semanticGroup;

  void _pick(String next) {
    if (next == value) return;
    HapticFeedback.selectionClick();
    onChanged(next);
  }

  @override
  Widget build(BuildContext context) {
    return LayoutBuilder(builder: (context, box) {
      const pad = 3.0;
      final cell = (box.maxWidth - 2 * pad - 2) / 11;
      void slide(double dx) => _pick('${((dx - pad) / cell).floor().clamp(0, 10)}');
      return GestureDetector(
        onHorizontalDragStart: (d) => slide(d.localPosition.dx),
        onHorizontalDragUpdate: (d) => slide(d.localPosition.dx),
        child: Container(
          height: 48,
          padding: const EdgeInsets.all(pad),
          decoration: BoxDecoration(
            color: Colors.white,
            borderRadius: BorderRadius.circular(16),
            border: Border.all(color: SkinColors.lineStrong),
          ),
          child: Row(children: [
            for (var n = 0; n <= 10; n++)
              SizedBox(
                width: cell,
                child: _ScaleCell(
                  number: n,
                  selected: value == '$n',
                  semanticLabel: '$semanticGroup: $n out of 10',
                  onTap: () => _pick('$n'),
                ),
              ),
          ]),
        ),
      );
    });
  }
}

class _ScaleCell extends StatelessWidget {
  const _ScaleCell({required this.number, required this.selected, required this.semanticLabel, required this.onTap});

  final int number;
  final bool selected;
  final String semanticLabel;
  final VoidCallback onTap;

  @override
  Widget build(BuildContext context) {
    return Semantics(
      button: true,
      selected: selected,
      inMutuallyExclusiveGroup: true,
      label: semanticLabel,
      excludeSemantics: true,
      child: GestureDetector(
        behavior: HitTestBehavior.opaque,
        onTap: onTap,
        child: Center(
          child: AnimatedContainer(
            duration: const Duration(milliseconds: 200),
            curve: Curves.easeOutBack,
            width: selected ? 36 : 30,
            height: selected ? 40 : 34,
            alignment: Alignment.center,
            decoration: BoxDecoration(
              color: selected ? SkinColors.primary : Colors.transparent,
              borderRadius: BorderRadius.circular(11),
              boxShadow: selected ? glow(SkinColors.primary, y: 8, blur: 18, spread: -8) : const [],
            ),
            child: Text(
              '$number',
              maxLines: 1,
              softWrap: false,
              style: TextStyle(
                fontSize: selected ? 16 : 14.5,
                fontWeight: FontWeight.w700,
                color: selected ? Colors.white : SkinColors.muted,
                fontFeatures: const [FontFeature.tabularFigures()],
              ),
            ),
          ),
        ),
      ),
    );
  }
}

/// A small "Not sure" pill, beside a scale question.
class NotSurePill extends StatelessWidget {
  const NotSurePill({super.key, required this.selected, required this.onTap, required this.semanticGroup});

  final bool selected;
  final VoidCallback onTap;
  final String semanticGroup;

  @override
  Widget build(BuildContext context) {
    return Semantics(
      button: true,
      selected: selected,
      inMutuallyExclusiveGroup: true,
      label: '$semanticGroup: Not sure',
      excludeSemantics: true,
      child: GestureDetector(
        onTap: onTap,
        child: AnimatedContainer(
          duration: const Duration(milliseconds: 180),
          padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 8),
          decoration: BoxDecoration(
            color: selected ? SkinColors.accentSoft : Colors.white,
            borderRadius: BorderRadius.circular(999),
            border: Border.all(color: selected ? SkinColors.primary.withValues(alpha: 0.35) : SkinColors.lineStrong),
          ),
          child: Text('Not sure',
              style: TextStyle(
                fontSize: 13.5,
                fontWeight: FontWeight.w600,
                color: selected ? SkinColors.ink : SkinColors.muted,
              )),
        ),
      ),
    );
  }
}

/// Step 2: the six questions about the spot. [answers] maps each field to its answer ("" = not sure).
class QuestionsPanel extends StatelessWidget {
  const QuestionsPanel({super.key, required this.answers, required this.onChanged});

  final Map<String, String> answers;
  final void Function(String field, String value) onChanged;

  static int answeredCount(Map<String, String> answers) =>
      questions.where((q) => (answers[q.field] ?? '').isNotEmpty).length;

  @override
  Widget build(BuildContext context) {
    final count = answeredCount(answers);
    return Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        Text('$count of 6 answered. “Not sure” is always fine.',
            key: const Key('answered-count'), style: Theme.of(context).textTheme.bodySmall),
        const SizedBox(height: 4),
        for (final (i, q) in questions.indexed) ...[
          if (i > 0) const Divider(),
          Padding(
            padding: const EdgeInsets.symmetric(vertical: 14),
            child: _QuestionRow(question: q, value: answers[q.field] ?? '', onChanged: (v) => onChanged(q.field, v)),
          ),
        ],
      ],
    );
  }
}

class _QuestionRow extends StatelessWidget {
  const _QuestionRow({required this.question, required this.value, required this.onChanged});

  final Question question;
  final String value;
  final ValueChanged<String> onChanged;

  @override
  Widget build(BuildContext context) {
    const labelStyle = TextStyle(fontSize: 16, fontWeight: FontWeight.w600, height: 1.35);
    if (question.kind == QuestionKind.yesNo) {
      return Column(crossAxisAlignment: CrossAxisAlignment.stretch, children: [
        Text(question.text, style: labelStyle),
        const SizedBox(height: 10),
        ChoicePills(
          key: Key('q-${question.field}'),
          options: const [('yes', 'Yes'), ('no', 'No'), ('', 'Not sure')],
          value: value,
          onChanged: onChanged,
          semanticGroup: question.text,
        ),
      ]);
    }
    return Column(crossAxisAlignment: CrossAxisAlignment.stretch, children: [
      Row(children: [
        Expanded(child: Text(question.text, style: labelStyle)),
        NotSurePill(selected: value.isEmpty, onTap: () => onChanged(''), semanticGroup: question.text),
      ]),
      const SizedBox(height: 10),
      ScaleTrack(key: Key('q-${question.field}'), value: value, onChanged: onChanged, semanticGroup: question.text),
      const SizedBox(height: 6),
      Text('0 = not at all  ·  10 = the worst you can imagine', style: Theme.of(context).textTheme.bodySmall),
    ]);
  }
}
