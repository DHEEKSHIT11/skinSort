import 'dart:async';
import 'dart:math' as math;

import 'package:flutter/material.dart';
import 'package:flutter_svg/flutter_svg.dart';

import '../theme.dart';

/// True when the system asks for less motion (and in tests): looping animations then stand still.
bool reduceMotion(BuildContext context) => MediaQuery.maybeDisableAnimationsOf(context) ?? false;

/// The SkinSort mark: a camera sorting into three tiers. [onDark] uses the light-on-navy variant.
class LogoMark extends StatelessWidget {
  const LogoMark({super.key, this.height = 32, this.onDark = false});

  final double height;
  final bool onDark;

  @override
  Widget build(BuildContext context) => SvgPicture.asset(
        onDark ? 'assets/brand/logo-mark-dark.svg' : 'assets/brand/logo-mark.svg',
        height: height,
        excludeFromSemantics: true,
      );
}

/// Logo and name, as in the website's top bar.
class Brand extends StatelessWidget {
  const Brand({super.key, this.onDark = false, this.subtitle, this.size = 22});

  final bool onDark;
  final String? subtitle;
  final double size;

  @override
  Widget build(BuildContext context) {
    return Semantics(
      label: 'SkinSort',
      excludeSemantics: true,
      child: Row(
        mainAxisSize: MainAxisSize.min,
        children: [
          LogoMark(height: size * 1.45, onDark: onDark),
          SizedBox(width: size * 0.45),
          Text('SkinSort',
              style: TextStyle(
                fontSize: size,
                fontWeight: FontWeight.w800,
                letterSpacing: -size * 0.03,
                color: onDark ? Colors.white : SkinColors.ink,
              )),
          if (subtitle != null) ...[
            const SizedBox(width: 8),
            Text(subtitle!,
                style: TextStyle(
                    fontSize: size * 0.66,
                    fontWeight: FontWeight.w500,
                    color: onDark ? SkinColors.onDarkMuted : SkinColors.muted)),
          ],
        ],
      ),
    );
  }
}

/// The light aqua page background: a soft gradient, slow drifting light and a faint dot grid.
class AquaBackground extends StatefulWidget {
  const AquaBackground({super.key, required this.child});

  final Widget child;

  @override
  State<AquaBackground> createState() => _AquaBackgroundState();
}

class _AquaBackgroundState extends State<AquaBackground> with SingleTickerProviderStateMixin {
  late final _drift = AnimationController(vsync: this, duration: const Duration(seconds: 22));

  @override
  void didChangeDependencies() {
    super.didChangeDependencies();
    if (reduceMotion(context)) {
      _drift.stop();
    } else if (!_drift.isAnimating) {
      _drift.repeat(reverse: true);
    }
  }

  @override
  void dispose() {
    _drift.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    return DecoratedBox(
      decoration: const BoxDecoration(
        gradient: LinearGradient(
          begin: Alignment.topCenter,
          end: Alignment.bottomCenter,
          colors: [SkinColors.bg, Color(0xFFDFF1F4), SkinColors.bg],
          stops: [0, 0.45, 1],
        ),
      ),
      // expand: the background fills the screen even when the page is shorter than it
      child: Stack(
        fit: StackFit.expand,
        children: [
          Positioned.fill(
            child: IgnorePointer(
              child: AnimatedBuilder(
                animation: _drift,
                builder: (context, _) {
                  final t = Curves.easeInOut.transform(_drift.value);
                  return Stack(children: [
                    _Glow(left: -180 + 90 * t, top: -200 + 60 * t, size: 520, color: Colors.white, opacity: 0.9),
                    _Glow(right: -170 + 110 * t, bottom: -200 + 50 * t, size: 470, color: SkinColors.sky, opacity: 0.32),
                    _Glow(right: -60 - 50 * t, top: 300 + 40 * t, size: 300, color: const Color(0xFF2A9AA3), opacity: 0.12),
                  ]);
                },
              ),
            ),
          ),
          const Positioned.fill(child: IgnorePointer(child: _DotGrid(color: Color(0x2917808A)))),
          widget.child,
        ],
      ),
    );
  }
}

class _Glow extends StatelessWidget {
  const _Glow({this.left, this.top, this.right, this.bottom, required this.size, required this.color, required this.opacity});

  final double? left, top, right, bottom;
  final double size;
  final Color color;
  final double opacity;

  @override
  Widget build(BuildContext context) {
    return Positioned(
      left: left,
      top: top,
      right: right,
      bottom: bottom,
      width: size,
      height: size,
      child: DecoratedBox(
        decoration: BoxDecoration(
          shape: BoxShape.circle,
          gradient: RadialGradient(colors: [color.withValues(alpha: opacity), color.withValues(alpha: 0)]),
        ),
      ),
    );
  }
}

/// A faint grid of dots that fades out away from the top, like the web pages' background.
class _DotGrid extends StatelessWidget {
  const _DotGrid({required this.color, this.fadeFromTop = true});

  final Color color;
  final bool fadeFromTop;

  @override
  Widget build(BuildContext context) {
    return ShaderMask(
      blendMode: BlendMode.dstIn,
      shaderCallback: (rect) => RadialGradient(
        center: fadeFromTop ? const Alignment(0, -0.6) : const Alignment(0, 0.6),
        radius: 0.9,
        colors: const [Colors.black, Colors.transparent],
      ).createShader(rect),
      child: CustomPaint(painter: _DotPainter(color), size: Size.infinite),
    );
  }
}

class _DotPainter extends CustomPainter {
  _DotPainter(this.color);

  final Color color;

  @override
  void paint(Canvas canvas, Size size) {
    final paint = Paint()..color = color;
    const gap = 26.0;
    for (var y = gap / 2; y < size.height; y += gap) {
      for (var x = gap / 2; x < size.width; x += gap) {
        canvas.drawCircle(Offset(x, y), 1, paint);
      }
    }
  }

  @override
  bool shouldRepaint(_DotPainter oldDelegate) => oldDelegate.color != color;
}

/// The navy-teal panel of the website's sign-in page.
class NavyBackground extends StatelessWidget {
  const NavyBackground({super.key, required this.child, this.borderRadius});

  final Widget child;
  final BorderRadius? borderRadius;

  @override
  Widget build(BuildContext context) {
    return ClipRRect(
      borderRadius: borderRadius ?? BorderRadius.zero,
      child: DecoratedBox(
        decoration: const BoxDecoration(
          gradient: LinearGradient(
            begin: Alignment(-0.6, -1),
            end: Alignment(0.6, 1),
            colors: [SkinColors.navyLight, SkinColors.navy],
          ),
        ),
        child: Stack(children: [
          const _Glow(left: -140, bottom: -160, size: 460, color: SkinColors.sky, opacity: 0.32),
          const _Glow(right: -120, top: -140, size: 380, color: Color(0xFF2A9AA3), opacity: 0.32),
          const Positioned.fill(child: IgnorePointer(child: _DotGrid(color: Color(0x297FD6E3), fadeFromTop: false))),
          child,
        ]),
      ),
    );
  }
}

/// A frosted white card, as the web pages' panels.
class GlassCard extends StatelessWidget {
  const GlassCard({super.key, required this.child, this.padding = const EdgeInsets.all(20), this.radius = 26});

  final Widget child;
  final EdgeInsetsGeometry padding;
  final double radius;

  @override
  Widget build(BuildContext context) {
    return Container(
      decoration: BoxDecoration(
        color: SkinColors.surface,
        borderRadius: BorderRadius.circular(radius),
        border: Border.all(color: SkinColors.glassEdge),
        boxShadow: cardShadow,
      ),
      padding: padding,
      child: child,
    );
  }
}

enum StatusKind { ok, warn, bad, info }

/// A coloured message box (the website's `.status ok|warn|bad`).
class StatusBox extends StatelessWidget {
  const StatusBox({super.key, required this.kind, required this.title, this.items = const [], this.action, this.busy = false});

  final StatusKind kind;
  final String title;
  final List<String> items;
  final Widget? action;
  final bool busy;

  @override
  Widget build(BuildContext context) {
    final (fg, bg, icon) = switch (kind) {
      StatusKind.ok => (SkinColors.ok, SkinColors.okBg, Icons.check_circle_rounded),
      StatusKind.warn => (SkinColors.warn, SkinColors.warnBg, Icons.info_rounded),
      StatusKind.bad => (SkinColors.bad, SkinColors.badBg, Icons.error_rounded),
      StatusKind.info => (SkinColors.deep, SkinColors.accentSoft, Icons.info_outline_rounded),
    };
    return Semantics(
      liveRegion: true,
      container: true,
      child: Container(
        width: double.infinity,
        padding: const EdgeInsets.fromLTRB(14, 12, 14, 12),
        decoration: BoxDecoration(color: bg, borderRadius: BorderRadius.circular(14)),
        child: Row(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Padding(
              padding: const EdgeInsets.only(top: 1),
              child: busy
                  ? SizedBox(width: 18, height: 18, child: CircularProgressIndicator(strokeWidth: 2.2, color: fg))
                  : Icon(icon, size: 19, color: fg),
            ),
            const SizedBox(width: 10),
            Expanded(
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Text(title, style: TextStyle(color: fg, fontWeight: FontWeight.w700, fontSize: 14.5, height: 1.4)),
                  for (final item in items)
                    Padding(
                      padding: const EdgeInsets.only(top: 5),
                      child: Row(crossAxisAlignment: CrossAxisAlignment.start, children: [
                        Padding(
                          padding: const EdgeInsets.only(top: 7, right: 8),
                          child: Container(width: 5, height: 5, decoration: BoxDecoration(color: fg, shape: BoxShape.circle)),
                        ),
                        Expanded(
                            child: Text(item,
                                style: TextStyle(color: fg.withValues(alpha: 0.9), fontSize: 14, height: 1.45))),
                      ]),
                    ),
                  if (action != null) Padding(padding: const EdgeInsets.only(top: 4), child: action!),
                ],
              ),
            ),
          ],
        ),
      ),
    );
  }
}

/// The main action: a teal pill with a soft teal glow. Shows a spinner and [busyLabel] while busy.
class PrimaryButton extends StatelessWidget {
  const PrimaryButton({
    super.key,
    required this.label,
    required this.onPressed,
    this.icon,
    this.busy = false,
    this.busyLabel,
    this.expand = true,
  });

  final String label;
  final VoidCallback? onPressed;
  final IconData? icon;
  final bool busy;
  final String? busyLabel;
  final bool expand;

  @override
  Widget build(BuildContext context) {
    final enabled = onPressed != null && !busy;
    final button = FilledButton(
      onPressed: enabled ? onPressed : null,
      style: busy
          ? FilledButton.styleFrom(
              disabledBackgroundColor: SkinColors.primary.withValues(alpha: 0.85),
              disabledForegroundColor: Colors.white)
          : null,
      child: Row(
        mainAxisSize: MainAxisSize.min,
        children: [
          if (busy)
            const SizedBox(width: 18, height: 18, child: CircularProgressIndicator(strokeWidth: 2.4, color: Colors.white))
          else if (icon != null)
            Icon(icon, size: 20),
          if (busy || icon != null) const SizedBox(width: 10),
          Flexible(child: Text(busy ? (busyLabel ?? label) : label, overflow: TextOverflow.ellipsis)),
        ],
      ),
    );
    return AnimatedContainer(
      duration: const Duration(milliseconds: 250),
      width: expand ? double.infinity : null,
      decoration: BoxDecoration(
        borderRadius: BorderRadius.circular(999),
        boxShadow: enabled || busy ? glow(SkinColors.primary, y: 14, blur: 30, spread: -14) : const [],
      ),
      child: button,
    );
  }
}

/// The quiet action: a white pill.
class SecondaryButton extends StatelessWidget {
  const SecondaryButton({super.key, required this.label, required this.onPressed, this.icon, this.expand = true});

  final String label;
  final VoidCallback? onPressed;
  final IconData? icon;
  final bool expand;

  @override
  Widget build(BuildContext context) {
    final text = Text(label, overflow: TextOverflow.ellipsis);
    final child = icon == null
        ? text
        : Row(mainAxisSize: MainAxisSize.min, children: [
            Icon(icon, size: 20),
            const SizedBox(width: 10),
            Flexible(child: text),
          ]);
    return SizedBox(width: expand ? double.infinity : null, child: OutlinedButton(onPressed: onPressed, child: child));
  }
}

/// "Waiting for a dermatologist" or "Reviewed". The only thing a patient learns about a case.
class CaseStatusBadge extends StatelessWidget {
  const CaseStatusBadge({super.key, required this.reviewed});

  final bool reviewed;

  @override
  Widget build(BuildContext context) {
    final fg = reviewed ? SkinColors.ok : SkinColors.primary;
    return Container(
      padding: const EdgeInsets.fromLTRB(10, 5, 12, 5),
      decoration: BoxDecoration(
        color: reviewed ? SkinColors.okBg : SkinColors.accentSoft,
        borderRadius: BorderRadius.circular(999),
      ),
      child: Row(mainAxisSize: MainAxisSize.min, children: [
        reviewed ? Icon(Icons.check_rounded, size: 15, color: fg) : LiveDot(color: fg),
        const SizedBox(width: 7),
        Flexible(
          child: Text(reviewed ? 'Reviewed' : 'Waiting for a dermatologist',
              style: TextStyle(color: fg, fontWeight: FontWeight.w700, fontSize: 13.5)),
        ),
      ]),
    );
  }
}

/// A small dot with a pulsing ring: something is in progress.
class LiveDot extends StatefulWidget {
  const LiveDot({super.key, required this.color, this.size = 7});

  final Color color;
  final double size;

  @override
  State<LiveDot> createState() => _LiveDotState();
}

class _LiveDotState extends State<LiveDot> with SingleTickerProviderStateMixin {
  late final _pulse = AnimationController(vsync: this, duration: const Duration(milliseconds: 1800));

  @override
  void didChangeDependencies() {
    super.didChangeDependencies();
    if (reduceMotion(context)) {
      _pulse.stop();
    } else if (!_pulse.isAnimating) {
      _pulse.repeat();
    }
  }

  @override
  void dispose() {
    _pulse.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    return SizedBox.square(
      dimension: widget.size + 8,
      child: AnimatedBuilder(
        animation: _pulse,
        builder: (context, _) => Center(
          child: Container(
            width: widget.size,
            height: widget.size,
            decoration: BoxDecoration(
              color: widget.color,
              shape: BoxShape.circle,
              boxShadow: [
                BoxShadow(
                  color: widget.color.withValues(alpha: 0.55 * (1 - _pulse.value)),
                  spreadRadius: 5 * _pulse.value,
                ),
              ],
            ),
          ),
        ),
      ),
    );
  }
}

/// Fades and rises in, after [delay]: the website's "rise-in".
class Reveal extends StatefulWidget {
  const Reveal({super.key, required this.child, this.delay = Duration.zero, this.offset = 22});

  final Widget child;
  final Duration delay;
  final double offset;

  @override
  State<Reveal> createState() => _RevealState();
}

class _RevealState extends State<Reveal> with SingleTickerProviderStateMixin {
  late final _controller = AnimationController(vsync: this, duration: const Duration(milliseconds: 650));
  late final _curve = CurvedAnimation(parent: _controller, curve: const Cubic(0.2, 0.8, 0.2, 1));
  Timer? _timer;
  bool _started = false;

  @override
  void didChangeDependencies() {
    super.didChangeDependencies();
    if (_started) return;
    _started = true;
    if (reduceMotion(context)) {
      _controller.value = 1;
    } else if (widget.delay == Duration.zero) {
      _controller.forward();
    } else {
      _timer = Timer(widget.delay, () {
        if (mounted) _controller.forward();
      });
    }
  }

  @override
  void dispose() {
    _timer?.cancel();
    _curve.dispose();
    _controller.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    return AnimatedBuilder(
      animation: _curve,
      child: widget.child,
      builder: (context, child) => Opacity(
        opacity: _curve.value.clamp(0.0, 1.0),
        child: Transform.translate(offset: Offset(0, widget.offset * (1 - _curve.value)), child: child),
      ),
    );
  }
}

/// A light beam that sweeps over a photo, as the website does when it checks one.
class ScanBeam extends StatefulWidget {
  const ScanBeam({super.key, this.repeat = true});

  final bool repeat;

  @override
  State<ScanBeam> createState() => _ScanBeamState();
}

class _ScanBeamState extends State<ScanBeam> with SingleTickerProviderStateMixin {
  late final _controller = AnimationController(vsync: this, duration: const Duration(milliseconds: 1300));

  @override
  void didChangeDependencies() {
    super.didChangeDependencies();
    if (reduceMotion(context)) return;
    if (widget.repeat) {
      _controller.repeat(reverse: true);
    } else if (_controller.status == AnimationStatus.dismissed) {
      _controller.forward();
    }
  }

  @override
  void dispose() {
    _controller.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    if (reduceMotion(context)) return const SizedBox.shrink();
    return LayoutBuilder(
      builder: (context, box) => AnimatedBuilder(
        animation: _controller,
        builder: (context, _) {
          final t = Curves.easeInOut.transform(_controller.value);
          final fade = widget.repeat ? 1.0 : math.min(1.0, (1 - _controller.value) * 6);
          return Stack(children: [
            Positioned(
              left: 0,
              right: 0,
              top: (box.maxHeight - 3) * t,
              height: 3,
              child: Opacity(
                opacity: fade,
                child: DecoratedBox(
                  decoration: BoxDecoration(
                    color: SkinColors.sky,
                    borderRadius: BorderRadius.circular(3),
                    boxShadow: [BoxShadow(color: SkinColors.sky.withValues(alpha: 0.7), blurRadius: 14, spreadRadius: 2)],
                  ),
                ),
              ),
            ),
          ]);
        },
      ),
    );
  }
}

/// "Step 1 of 3" with a live dot.
class StepLabel extends StatelessWidget {
  const StepLabel(this.text, {super.key});

  final String text;

  @override
  Widget build(BuildContext context) {
    return Row(children: [
      const LiveDot(color: SkinColors.primary, size: 7),
      const SizedBox(width: 4),
      Text(text, style: const TextStyle(color: SkinColors.primary, fontWeight: FontWeight.w700, fontSize: 13.5)),
    ]);
  }
}

/// The website's safety line. Shown wherever a patient might wait for the review.
class SafetyNote extends StatelessWidget {
  const SafetyNote({super.key});

  static const text = 'If a spot bleeds heavily, grows quickly or you feel unwell, contact your doctor '
      'or emergency services. Do not wait for this review.';

  @override
  Widget build(BuildContext context) {
    return Row(crossAxisAlignment: CrossAxisAlignment.start, children: [
      const Padding(
        padding: EdgeInsets.only(top: 2),
        child: Icon(Icons.health_and_safety_outlined, size: 18, color: SkinColors.muted),
      ),
      const SizedBox(width: 8),
      Expanded(child: Text(text, style: Theme.of(context).textTheme.bodySmall)),
    ]);
  }
}

/// "Student project, not a medical device."
class ProjectNote extends StatelessWidget {
  const ProjectNote({super.key, this.onDark = false, this.align = TextAlign.center});

  static const text = 'SkinSort is a student project (IE7374 MLOps, Team 18) built on public research '
      'datasets. It is not a medical device and does not give medical advice.';

  final bool onDark;
  final TextAlign align;

  @override
  Widget build(BuildContext context) {
    return Text(text,
        textAlign: align,
        style: TextStyle(fontSize: 12.5, height: 1.45, color: onDark ? SkinColors.onDarkMuted : SkinColors.muted));
  }
}

/// A dashed rounded border (the website's empty state and photo drop area).
class DashedBorder extends StatelessWidget {
  const DashedBorder({
    super.key,
    required this.child,
    this.radius = 22,
    this.color = SkinColors.lineStrong,
    this.strokeWidth = 1.6,
    this.fill = const Color(0x8CFFFFFF),
  });

  final Widget child;
  final double radius;
  final Color color;
  final double strokeWidth;
  final Color fill;

  @override
  Widget build(BuildContext context) {
    return CustomPaint(
      painter: _DashedPainter(radius: radius, color: color, strokeWidth: strokeWidth, fill: fill),
      child: ClipRRect(borderRadius: BorderRadius.circular(radius), child: child),
    );
  }
}

class _DashedPainter extends CustomPainter {
  _DashedPainter({required this.radius, required this.color, required this.strokeWidth, required this.fill});

  final double radius;
  final Color color;
  final double strokeWidth;
  final Color fill;

  @override
  void paint(Canvas canvas, Size size) {
    final rect = RRect.fromRectAndRadius(
        (Offset.zero & size).deflate(strokeWidth / 2), Radius.circular(radius));
    canvas.drawRRect(rect, Paint()..color = fill);
    final paint = Paint()
      ..color = color
      ..style = PaintingStyle.stroke
      ..strokeWidth = strokeWidth
      ..strokeCap = StrokeCap.round;
    const dash = 7.0, gap = 6.0;
    for (final metric in (Path()..addRRect(rect)).computeMetrics()) {
      for (var d = 0.0; d < metric.length; d += dash + gap) {
        canvas.drawPath(metric.extractPath(d, math.min(d + dash, metric.length)), paint);
      }
    }
  }

  @override
  bool shouldRepaint(_DashedPainter old) =>
      old.radius != radius || old.color != color || old.strokeWidth != strokeWidth || old.fill != fill;
}
