import 'dart:async';

import 'package:flutter/material.dart';
import 'package:flutter/services.dart';

import '../app.dart';
import '../theme.dart';
import '../widgets/common.dart';

/// The first screen: the brand, what SkinSort does and how it works.
class WelcomeScreen extends StatelessWidget {
  const WelcomeScreen({super.key});

  @override
  Widget build(BuildContext context) {
    final text = Theme.of(context).textTheme;
    final bottomInset = MediaQuery.paddingOf(context).bottom;
    return AnnotatedRegion<SystemUiOverlayStyle>(
      value: SystemUiOverlayStyle.light,
      child: Scaffold(
        body: LayoutBuilder(
          builder: (context, box) => SingleChildScrollView(
            child: ConstrainedBox(
              constraints: BoxConstraints(minHeight: box.maxHeight),
              child: IntrinsicHeight(
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.stretch,
                  children: [
                    const _Hero(),
                    Expanded(
                      child: Padding(
                        padding: EdgeInsets.fromLTRB(24, 24, 24, bottomInset + 14),
                        child: Column(
                          crossAxisAlignment: CrossAxisAlignment.stretch,
                          children: [
                            Reveal(delay: const Duration(milliseconds: 250), child: Text('How it works', style: text.titleLarge)),
                            const SizedBox(height: 12),
                            const _Step(
                              number: 1,
                              delay: 350,
                              icon: Icons.photo_camera_outlined,
                              title: 'Take one photo of the spot',
                              detail: 'Close up, in daylight. We check that it is clear.',
                            ),
                            const _Step(
                              number: 2,
                              delay: 470,
                              icon: Icons.fact_check_outlined,
                              title: 'Answer six short questions',
                              detail: 'Itch, pain and how the spot has changed.',
                            ),
                            const _Step(
                              number: 3,
                              delay: 590,
                              icon: Icons.medical_services_outlined,
                              title: 'A dermatologist reviews it',
                              detail: 'Urgent-looking cases are seen first. The clinic contacts you.',
                            ),
                            const Spacer(),
                            const SizedBox(height: 18),
                            Reveal(
                              delay: const Duration(milliseconds: 650),
                              child: Column(children: [
                                PrimaryButton(
                                  key: const Key('welcome-create'),
                                  label: 'Create a free account',
                                  onPressed: () => Go.signIn(context, signUp: true),
                                ),
                                const SizedBox(height: 10),
                                SecondaryButton(
                                  key: const Key('welcome-signin'),
                                  label: 'I already have an account',
                                  onPressed: () => Go.signIn(context),
                                ),
                              ]),
                            ),
                            const SizedBox(height: 14),
                            const ProjectNote(),
                          ],
                        ),
                      ),
                    ),
                  ],
                ),
              ),
            ),
          ),
        ),
      ),
    );
  }
}

class _Hero extends StatelessWidget {
  const _Hero();

  @override
  Widget build(BuildContext context) {
    const headline = TextStyle(fontSize: 33, fontWeight: FontWeight.w800, height: 1.08, letterSpacing: -1.4);
    return NavyBackground(
      borderRadius: const BorderRadius.vertical(bottom: Radius.circular(36)),
      child: SafeArea(
        bottom: false,
        child: Padding(
          padding: const EdgeInsets.fromLTRB(24, 10, 24, 26),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              const Brand(onDark: true, subtitle: 'for patients'),
              const SizedBox(height: 26),
              Reveal(
                delay: const Duration(milliseconds: 80),
                child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
                  const Text('Follow your case,', style: headline, textAlign: TextAlign.left),
                  ShaderMask(
                    blendMode: BlendMode.srcIn,
                    shaderCallback: (rect) =>
                        const LinearGradient(colors: [SkinColors.onDarkAccent, Colors.white]).createShader(rect),
                    child: const Text('from photo to review.', style: headline),
                  ),
                ]).withWhiteText(),
              ),
              const SizedBox(height: 12),
              const Reveal(
                delay: Duration(milliseconds: 160),
                child: Text(
                  'One photo and six short questions. A dermatologist looks at every case.',
                  style: TextStyle(color: SkinColors.onDarkMuted, fontSize: 16, height: 1.5),
                ),
              ),
              const SizedBox(height: 20),
              const Reveal(delay: Duration(milliseconds: 260), child: _ExampleCase()),
            ],
          ),
        ),
      ),
    );
  }
}

extension on Widget {
  Widget withWhiteText() => DefaultTextStyle.merge(style: const TextStyle(color: Colors.white), child: this);
}

/// A sample case on the welcome screen: the photo is scanned, waits, then shows as reviewed.
/// Only the status, as in the real app.
class _ExampleCase extends StatefulWidget {
  const _ExampleCase();

  @override
  State<_ExampleCase> createState() => _ExampleCaseState();
}

class _ExampleCaseState extends State<_ExampleCase> {
  bool _reviewed = false;
  Timer? _timer;

  @override
  void didChangeDependencies() {
    super.didChangeDependencies();
    if (_timer == null && !reduceMotion(context)) {
      _timer = Timer.periodic(const Duration(milliseconds: 3600), (_) => setState(() => _reviewed = !_reviewed));
    }
  }

  @override
  void dispose() {
    _timer?.cancel();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    return ExcludeSemantics(
      child: Container(
        padding: const EdgeInsets.all(12),
        decoration: BoxDecoration(
          color: Colors.white.withValues(alpha: 0.08),
          borderRadius: BorderRadius.circular(22),
          border: Border.all(color: Colors.white.withValues(alpha: 0.14)),
        ),
        child: Row(children: [
          ClipRRect(
            borderRadius: BorderRadius.circular(14),
            child: const SizedBox.square(
              dimension: 54,
              child: Stack(fit: StackFit.expand, children: [SkinSpotArt(), ScanBeam()]),
            ),
          ),
          const SizedBox(width: 12),
          Expanded(
            child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
              const Text('Example case',
                  style: TextStyle(color: Colors.white, fontWeight: FontWeight.w700, fontSize: 14.5)),
              const SizedBox(height: 6),
              AnimatedSwitcher(
                duration: const Duration(milliseconds: 450),
                switchInCurve: Curves.easeOutBack,
                transitionBuilder: (child, animation) => FadeTransition(
                  opacity: animation,
                  child: ScaleTransition(scale: Tween(begin: 0.9, end: 1.0).animate(animation), child: child),
                ),
                layoutBuilder: (current, previous) =>
                    Stack(alignment: Alignment.centerLeft, children: [...previous, ?current]),
                child: CaseStatusBadge(key: ValueKey(_reviewed), reviewed: _reviewed),
              ),
            ]),
          ),
        ]),
      ),
    );
  }
}

/// A drawn skin spot (no real photo on the welcome screen).
class SkinSpotArt extends StatelessWidget {
  const SkinSpotArt({super.key});

  @override
  Widget build(BuildContext context) {
    return const DecoratedBox(
      decoration: BoxDecoration(
        gradient: RadialGradient(
          center: Alignment(0.1, 0.05),
          radius: 0.95,
          colors: [Color(0xFF6E4636), Color(0xFF9A6A55), Color(0xFFD9A487), Color(0xFFE8BFA3)],
          stops: [0, 0.2, 0.42, 1],
        ),
      ),
    );
  }
}

class _Step extends StatelessWidget {
  const _Step({required this.number, required this.delay, required this.icon, required this.title, required this.detail});

  final int number;
  final int delay;
  final IconData icon;
  final String title;
  final String detail;

  @override
  Widget build(BuildContext context) {
    return Reveal(
      delay: Duration(milliseconds: delay),
      offset: 14,
      child: Padding(
        padding: const EdgeInsets.symmetric(vertical: 7),
        child: Row(crossAxisAlignment: CrossAxisAlignment.start, children: [
          Container(
            width: 40,
            height: 40,
            decoration: BoxDecoration(
              color: SkinColors.primary,
              shape: BoxShape.circle,
              boxShadow: [
                BoxShadow(color: SkinColors.primary.withValues(alpha: 0.14), spreadRadius: 5),
                ...glow(SkinColors.primary, y: 10, blur: 22, spread: -10),
              ],
            ),
            child: Icon(icon, color: Colors.white, size: 20, semanticLabel: 'Step $number'),
          ),
          const SizedBox(width: 14),
          Expanded(
            child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
              Text(title, style: const TextStyle(fontWeight: FontWeight.w700, fontSize: 16, height: 1.3)),
              const SizedBox(height: 2),
              Text(detail, style: Theme.of(context).textTheme.bodySmall),
            ]),
          ),
        ]),
      ),
    );
  }
}
