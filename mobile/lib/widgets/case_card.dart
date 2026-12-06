import 'package:flutter/material.dart';
import 'package:flutter/services.dart';

import '../api/models.dart';
import '../format.dart';
import '../questions.dart';
import '../theme.dart';
import 'common.dart';

/// One case in My cases: the photo, the status (waiting / reviewed), when it was sent and
/// reviewed, its reference and the answers. Never a tier, a score or a place in the queue.
class CaseCard extends StatelessWidget {
  const CaseCard({
    super.key,
    required this.item,
    required this.photo,
    this.onOpenPhoto,
    this.onToggleConsent,
    this.consentBusy = false,
    this.consentError = false,
    this.now,
  });

  final PatientCase item;
  final Future<Uint8List?> photo;
  final void Function(Uint8List bytes)? onOpenPhoto;

  /// "Stop using it" / "Allow it": change the consent to use this case for training.
  final VoidCallback? onToggleConsent;
  final bool consentBusy;

  /// The last change failed; the old value is still shown.
  final bool consentError;

  /// For tests: what "today" is.
  final DateTime? now;

  @override
  Widget build(BuildContext context) {
    final small = Theme.of(context).textTheme.bodySmall;
    final answered = [
      for (final q in questions)
        if ((item.answers[q.field] ?? '').isNotEmpty) (q.short, shortAnswer(item.answers[q.field]!)),
    ];
    return Container(
      decoration: BoxDecoration(
        color: SkinColors.surface,
        borderRadius: BorderRadius.circular(22),
        border: Border.all(color: SkinColors.glassEdge),
        boxShadow: cardShadow,
      ),
      child: ClipRRect(
        borderRadius: BorderRadius.circular(22),
        child: IntrinsicHeight(
          child: Row(crossAxisAlignment: CrossAxisAlignment.stretch, children: [
            if (item.reviewed) Container(width: 5, color: SkinColors.reviewedEdge),
            Expanded(
              child: Padding(
                padding: const EdgeInsets.all(14),
                child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
                  Row(crossAxisAlignment: CrossAxisAlignment.start, children: [
                    _Thumbnail(caseId: item.caseId, photo: photo, onOpen: onOpenPhoto),
                    const SizedBox(width: 14),
                    Expanded(
                      child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
                        CaseStatusBadge(reviewed: item.reviewed),
                        const SizedBox(height: 8),
                        _Meta(icon: Icons.upload_rounded, text: 'Sent ${formatWhen(item.submittedAt, now: now)}'),
                        if (item.reviewedAt != null)
                          _Meta(
                              icon: Icons.task_alt_rounded,
                              text: 'Reviewed ${formatWhen(item.reviewedAt!, now: now)}'),
                        _Reference(caseId: item.caseId),
                      ]),
                    ),
                  ]),
                  const SizedBox(height: 12),
                  Text(
                    item.reviewed
                        ? 'A dermatologist has reviewed your photo. The clinic will contact you about what happens next.'
                        : 'A dermatologist will review it. You do not need to do anything.',
                    style: const TextStyle(fontSize: 14.5, height: 1.45),
                  ),
                  if (answered.isNotEmpty) ...[
                    const SizedBox(height: 10),
                    Wrap(spacing: 6, runSpacing: 6, children: [
                      for (final (label, value) in answered) _AnswerChip(label: label, value: value),
                    ]),
                  ] else ...[
                    const SizedBox(height: 6),
                    Text('No answers given.', style: small),
                  ],
                  const SizedBox(height: 12),
                  const Divider(),
                  const SizedBox(height: 8),
                  _Consent(
                    caseId: item.caseId,
                    on: item.consentTraining,
                    busy: consentBusy,
                    error: consentError,
                    onToggle: onToggleConsent,
                  ),
                ]),
              ),
            ),
          ]),
        ),
      ),
    );
  }
}

/// Whether the case may be used to improve SkinSort, and the button to change it.
class _Consent extends StatelessWidget {
  const _Consent({required this.caseId, required this.on, required this.busy, required this.error, this.onToggle});

  final String caseId;
  final bool on;
  final bool busy;
  final bool error;
  final VoidCallback? onToggle;

  static const onText = 'You allow this case to be used to improve SkinSort (without your name or e-mail).';
  static const offText = 'This case is not used to improve SkinSort.';
  static const errorText = 'Could not change that setting. Please try again.';

  @override
  Widget build(BuildContext context) {
    return Row(crossAxisAlignment: CrossAxisAlignment.start, children: [
      Padding(
        padding: const EdgeInsets.only(top: 1),
        child: Icon(on ? Icons.volunteer_activism_outlined : Icons.lock_outline_rounded,
            size: 17, color: on ? SkinColors.primary : SkinColors.muted),
      ),
      const SizedBox(width: 8),
      Expanded(
        child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
          Text(on ? onText : offText,
              key: Key('consent-text-$caseId'),
              style: const TextStyle(fontSize: 13.5, height: 1.4, color: SkinColors.muted)),
          Row(children: [
            TextButton(
              key: Key('consent-toggle-$caseId'),
              onPressed: busy ? null : onToggle,
              style: TextButton.styleFrom(
                padding: const EdgeInsets.symmetric(horizontal: 2),
                minimumSize: const Size(0, 36),
                tapTargetSize: MaterialTapTargetSize.shrinkWrap,
                textStyle: const TextStyle(fontSize: 14, fontWeight: FontWeight.w700),
              ),
              child: Text(on ? 'Stop using it' : 'Allow it'),
            ),
            if (busy) ...[
              const SizedBox(width: 8),
              const SizedBox(width: 14, height: 14, child: CircularProgressIndicator(strokeWidth: 2)),
            ],
          ]),
          if (error)
            const Text(errorText,
                style: TextStyle(fontSize: 13.5, height: 1.4, color: SkinColors.bad, fontWeight: FontWeight.w600)),
        ]),
      ),
    ]);
  }
}

class _Meta extends StatelessWidget {
  const _Meta({required this.icon, required this.text});

  final IconData icon;
  final String text;

  @override
  Widget build(BuildContext context) {
    return Padding(
      padding: const EdgeInsets.only(bottom: 3),
      child: Row(children: [
        Icon(icon, size: 14, color: SkinColors.muted),
        const SizedBox(width: 5),
        Expanded(
          child: Text(text,
              style: const TextStyle(
                  fontSize: 13, color: SkinColors.muted, fontFeatures: [FontFeature.tabularFigures()])),
        ),
      ]),
    );
  }
}

/// The reference, tap to copy (the patient may need it to contact the clinic).
class _Reference extends StatelessWidget {
  const _Reference({required this.caseId});

  final String caseId;

  @override
  Widget build(BuildContext context) {
    return Semantics(
      button: true,
      label: 'Reference $caseId. Tap to copy.',
      excludeSemantics: true,
      child: InkWell(
        borderRadius: BorderRadius.circular(8),
        onTap: () async {
          await Clipboard.setData(ClipboardData(text: caseId));
          if (context.mounted) {
            ScaffoldMessenger.of(context)
              ..hideCurrentSnackBar()
              ..showSnackBar(const SnackBar(content: Text('Reference copied')));
          }
        },
        child: Padding(
          padding: const EdgeInsets.symmetric(vertical: 2),
          child: Row(children: [
            const Icon(Icons.tag_rounded, size: 14, color: SkinColors.muted),
            const SizedBox(width: 5),
            Flexible(
              child: Text('Ref $caseId',
                  overflow: TextOverflow.ellipsis,
                  style: const TextStyle(
                      fontSize: 13,
                      color: SkinColors.deep,
                      fontWeight: FontWeight.w700,
                      fontFeatures: [FontFeature.tabularFigures()])),
            ),
            const SizedBox(width: 4),
            const Icon(Icons.copy_rounded, size: 12, color: SkinColors.muted),
          ]),
        ),
      ),
    );
  }
}

class _AnswerChip extends StatelessWidget {
  const _AnswerChip({required this.label, required this.value});

  final String label;
  final String value;

  @override
  Widget build(BuildContext context) {
    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 9, vertical: 4),
      decoration: BoxDecoration(
        color: const Color(0xD9FFFFFF),
        borderRadius: BorderRadius.circular(9),
        border: Border.all(color: SkinColors.line),
      ),
      child: Text.rich(TextSpan(style: const TextStyle(fontSize: 13, color: SkinColors.ink), children: [
        TextSpan(text: '$label: ', style: const TextStyle(fontWeight: FontWeight.w700)),
        TextSpan(text: value),
      ])),
    );
  }
}

class _Thumbnail extends StatelessWidget {
  const _Thumbnail({required this.caseId, required this.photo, this.onOpen});

  final String caseId;
  final Future<Uint8List?> photo;
  final void Function(Uint8List bytes)? onOpen;

  static const size = 88.0;

  @override
  Widget build(BuildContext context) {
    return FutureBuilder<Uint8List?>(
      future: photo,
      builder: (context, snapshot) {
        final bytes = snapshot.data;
        final Widget content;
        if (bytes != null) {
          content = Hero(
            tag: 'photo-$caseId',
            child: Image.memory(bytes,
                fit: BoxFit.cover,
                cacheWidth: 300,
                gaplessPlayback: true,
                errorBuilder: (_, _, _) => const _NoPhoto()),
          );
        } else if (snapshot.connectionState == ConnectionState.done) {
          content = const _NoPhoto();
        } else {
          content = const Center(
              child: SizedBox(width: 18, height: 18, child: CircularProgressIndicator(strokeWidth: 2)));
        }
        return Semantics(
          image: true,
          label: 'Your photo for case $caseId',
          child: GestureDetector(
            onTap: bytes == null || onOpen == null ? null : () => onOpen!(bytes),
            child: Container(
              width: size,
              height: size,
              decoration: BoxDecoration(
                color: SkinColors.accentSoft,
                borderRadius: BorderRadius.circular(14),
                boxShadow: const [BoxShadow(color: Colors.white, spreadRadius: 2.5)],
              ),
              child: ClipRRect(
                borderRadius: BorderRadius.circular(14),
                child: Stack(fit: StackFit.expand, children: [
                  content,
                  if (bytes != null) const ScanBeam(repeat: false),
                ]),
              ),
            ),
          ),
        );
      },
    );
  }
}

class _NoPhoto extends StatelessWidget {
  const _NoPhoto();

  @override
  Widget build(BuildContext context) =>
      const Center(child: Icon(Icons.image_not_supported_outlined, color: SkinColors.muted));
}

/// The case's photo, full screen, to zoom in.
class PhotoViewer extends StatelessWidget {
  const PhotoViewer({super.key, required this.caseId, required this.bytes});

  final String caseId;
  final Uint8List bytes;

  @override
  Widget build(BuildContext context) {
    return AnnotatedRegion<SystemUiOverlayStyle>(
      value: SystemUiOverlayStyle.light,
      child: Scaffold(
        backgroundColor: SkinColors.navy,
        appBar: AppBar(
          systemOverlayStyle: SystemUiOverlayStyle.light,
          foregroundColor: Colors.white,
          title: Text('Ref $caseId', style: const TextStyle(color: Colors.white, fontWeight: FontWeight.w700, fontSize: 16)),
          leading: IconButton(
              tooltip: 'Close', icon: const Icon(Icons.close_rounded), onPressed: () => Navigator.of(context).pop()),
        ),
        body: Center(
          child: InteractiveViewer(
            maxScale: 5,
            child: Hero(tag: 'photo-$caseId', child: Image.memory(bytes, fit: BoxFit.contain)),
          ),
        ),
      ),
    );
  }
}
