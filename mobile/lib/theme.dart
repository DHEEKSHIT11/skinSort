import 'package:flutter/material.dart';
import 'package:flutter/services.dart';

/// The SkinSort "aqua" colours, from :root in src/serving/web/skinsort.css.
abstract final class SkinColors {
  static const bg = Color(0xFFE8F4F6);
  static const bg2 = Color(0xFFDCEFF2);
  static const ink = Color(0xFF10303B);
  static const muted = Color(0xFF4F6E78);
  static const primary = Color(0xFF17808A);
  static const primaryPressed = Color(0xFF126A73);
  static const accentSoft = Color(0xFFDAF1F3);
  static const sky = Color(0xFF4DC3D6);
  static const deep = Color(0xFF1C6670);
  static const navy = Color(0xFF0E2A35);
  static const navyLight = Color(0xFF13404D);
  static const reviewedEdge = Color(0xFF2A9AA3);

  static const ok = Color(0xFF0E6B4C);
  static const okBg = Color(0xFFDDF3EA);
  static const bad = Color(0xFFA52A21);
  static const badBg = Color(0xFFFDE4E2);
  static const warn = Color(0xFF7A5200);
  static const warnBg = Color(0xFFFCF0D9);

  static const line = Color(0x1F1C4A57); // rgba(28, 74, 87, 0.12)
  static const lineStrong = Color(0x381C4A57); // rgba(28, 74, 87, 0.22)
  static const surface = Color(0xC7FFFFFF); // glass card
  static const glassEdge = Color(0xE6FFFFFF);
  static const disabled = Color(0x1F1C4A57);
  static const disabledText = Color(0xFF6E8A93);

  // on the navy panels
  static const onDarkMuted = Color(0xFFB8D3DA);
  static const onDarkAccent = Color(0xFF7FD6E3);
}

const fontFamily = 'PlusJakartaSans';

/// The soft shadow under the web page's glass cards: 0 24px 50px -34px rgba(16, 48, 59, 0.4).
const cardShadow = [BoxShadow(color: Color(0x6610303B), offset: Offset(0, 24), blurRadius: 50, spreadRadius: -30)];

List<BoxShadow> glow(Color color, {double y = 12, double blur = 26, double spread = -12}) =>
    [BoxShadow(color: color.withValues(alpha: 0.55), offset: Offset(0, y), blurRadius: blur, spreadRadius: spread)];

ThemeData buildTheme() {
  const scheme = ColorScheme.light(
    primary: SkinColors.primary,
    onPrimary: Colors.white,
    secondary: SkinColors.sky,
    onSecondary: SkinColors.ink,
    surface: Colors.white,
    onSurface: SkinColors.ink,
    onSurfaceVariant: SkinColors.muted,
    error: SkinColors.bad,
    outline: SkinColors.lineStrong,
    outlineVariant: SkinColors.line,
  );
  final base = ThemeData(useMaterial3: true, colorScheme: scheme, fontFamily: fontFamily);
  // Plus Jakarta Sans is already open; Material's extra letter-spacing makes it look loose
  TextStyle? tight(TextStyle? style) => style?.copyWith(letterSpacing: 0);
  final m3 = base.textTheme;
  final text = m3
      .copyWith(
        bodyLarge: tight(m3.bodyLarge),
        bodyMedium: tight(m3.bodyMedium),
        bodySmall: tight(m3.bodySmall),
        titleMedium: tight(m3.titleMedium),
        titleSmall: tight(m3.titleSmall),
        labelLarge: tight(m3.labelLarge),
        labelMedium: tight(m3.labelMedium),
      )
      .apply(bodyColor: SkinColors.ink, displayColor: SkinColors.ink);
  const pill = StadiumBorder();
  const buttonText = TextStyle(fontFamily: fontFamily, fontSize: 16, fontWeight: FontWeight.w700);

  OutlineInputBorder field(Color color, [double width = 1]) =>
      OutlineInputBorder(borderRadius: BorderRadius.circular(14), borderSide: BorderSide(color: color, width: width));

  return base.copyWith(
    scaffoldBackgroundColor: SkinColors.bg,
    textTheme: text.copyWith(
      headlineLarge: text.headlineLarge?.copyWith(fontSize: 32, fontWeight: FontWeight.w800, height: 1.08, letterSpacing: -1.3),
      headlineMedium: text.headlineMedium?.copyWith(fontSize: 28, fontWeight: FontWeight.w800, height: 1.1, letterSpacing: -1.1),
      titleLarge: text.titleLarge?.copyWith(fontSize: 21, fontWeight: FontWeight.w800, letterSpacing: -0.6),
      titleMedium: text.titleMedium?.copyWith(fontSize: 16, fontWeight: FontWeight.w700),
      bodyLarge: text.bodyLarge?.copyWith(fontSize: 16, height: 1.5),
      bodyMedium: text.bodyMedium?.copyWith(fontSize: 15, height: 1.5),
      bodySmall: text.bodySmall?.copyWith(fontSize: 13.5, height: 1.45, color: SkinColors.muted),
      labelLarge: text.labelLarge?.copyWith(fontWeight: FontWeight.w700),
    ),
    appBarTheme: const AppBarTheme(
      systemOverlayStyle: SystemUiOverlayStyle.dark, // dark status bar icons on the light screens
      backgroundColor: Colors.transparent,
      surfaceTintColor: Colors.transparent,
      foregroundColor: SkinColors.ink,
      elevation: 0,
      scrolledUnderElevation: 0,
      centerTitle: false,
      titleTextStyle: TextStyle(fontFamily: fontFamily, fontSize: 18, fontWeight: FontWeight.w800, color: SkinColors.ink, letterSpacing: -0.4),
    ),
    filledButtonTheme: FilledButtonThemeData(
      style: ButtonStyle(
        shape: const WidgetStatePropertyAll(pill),
        minimumSize: const WidgetStatePropertyAll(Size(64, 54)),
        padding: const WidgetStatePropertyAll(EdgeInsets.symmetric(horizontal: 22)),
        textStyle: const WidgetStatePropertyAll(buttonText),
        elevation: const WidgetStatePropertyAll(0),
        backgroundColor: WidgetStateProperty.resolveWith((s) => s.contains(WidgetState.disabled)
            ? SkinColors.disabled
            : s.contains(WidgetState.pressed)
                ? SkinColors.primaryPressed
                : SkinColors.primary),
        foregroundColor: WidgetStateProperty.resolveWith(
            (s) => s.contains(WidgetState.disabled) ? SkinColors.disabledText : Colors.white),
      ),
    ),
    outlinedButtonTheme: OutlinedButtonThemeData(
      style: ButtonStyle(
        shape: const WidgetStatePropertyAll(pill),
        minimumSize: const WidgetStatePropertyAll(Size(64, 54)),
        padding: const WidgetStatePropertyAll(EdgeInsets.symmetric(horizontal: 22)),
        textStyle: const WidgetStatePropertyAll(buttonText),
        foregroundColor: const WidgetStatePropertyAll(SkinColors.ink),
        backgroundColor: const WidgetStatePropertyAll(Color(0xD9FFFFFF)),
        side: WidgetStateProperty.resolveWith((s) => BorderSide(
            color: s.contains(WidgetState.pressed) ? SkinColors.primary : SkinColors.lineStrong,
            width: s.contains(WidgetState.pressed) ? 1.5 : 1)),
      ),
    ),
    textButtonTheme: TextButtonThemeData(
      style: TextButton.styleFrom(
        foregroundColor: SkinColors.primary,
        textStyle: const TextStyle(fontFamily: fontFamily, fontSize: 15, fontWeight: FontWeight.w700),
        shape: pill,
      ),
    ),
    inputDecorationTheme: InputDecorationTheme(
      filled: true,
      fillColor: Colors.white,
      contentPadding: const EdgeInsets.symmetric(horizontal: 16, vertical: 15),
      hintStyle: const TextStyle(color: Color(0xFF8AA2AA), fontWeight: FontWeight.w500),
      helperStyle: const TextStyle(color: SkinColors.muted, fontSize: 13),
      border: field(SkinColors.lineStrong),
      enabledBorder: field(SkinColors.lineStrong),
      focusedBorder: field(SkinColors.primary, 1.6),
      errorBorder: field(SkinColors.bad),
      focusedErrorBorder: field(SkinColors.bad, 1.6),
    ),
    checkboxTheme: CheckboxThemeData(
      shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(5)),
      side: const BorderSide(color: SkinColors.lineStrong, width: 1.5),
    ),
    progressIndicatorTheme: const ProgressIndicatorThemeData(color: SkinColors.primary),
    snackBarTheme: const SnackBarThemeData(
      behavior: SnackBarBehavior.floating,
      backgroundColor: SkinColors.navy,
      contentTextStyle: TextStyle(fontFamily: fontFamily, color: Colors.white, fontWeight: FontWeight.w600),
      shape: StadiumBorder(),
    ),
    bottomSheetTheme: const BottomSheetThemeData(
      backgroundColor: Colors.white,
      surfaceTintColor: Colors.transparent,
      showDragHandle: true,
      shape: RoundedRectangleBorder(borderRadius: BorderRadius.vertical(top: Radius.circular(28))),
    ),
    dialogTheme: DialogThemeData(
      backgroundColor: Colors.white,
      surfaceTintColor: Colors.transparent,
      shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(24)),
    ),
    dividerTheme: const DividerThemeData(color: SkinColors.line, thickness: 1, space: 1),
  );
}
