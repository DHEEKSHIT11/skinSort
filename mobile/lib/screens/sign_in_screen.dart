import 'dart:async';

import 'package:flutter/material.dart';
import 'package:flutter/services.dart';

import '../api/api_client.dart';
import '../app.dart';
import '../auth/auth_client.dart';
import '../services.dart';
import '../theme.dart';
import '../widgets/common.dart';

/// Sign in, or create a free account (the website's /account page).
///
/// After Firebase has signed the patient in, the server must have their account record:
/// GET /me, and POST /me {name} to register (the server then emails the "confirm your address"
/// link, the first time only). Dermatologist accounts are signed out again: they use the website.
class SignInScreen extends StatefulWidget {
  const SignInScreen({super.key, this.startOnSignUp = false, this.notice, this.returnWhenDone = false});

  final bool startOnSignUp;

  /// Shown above the form, e.g. "You have been signed out".
  final String? notice;

  /// Pop back (with true) instead of opening My cases: used to sign in again in the middle of
  /// sending a photo, so the form is kept.
  final bool returnWhenDone;

  @override
  State<SignInScreen> createState() => _SignInScreenState();
}

class _SignInScreenState extends State<SignInScreen> {
  late bool _signUp = widget.startOnSignUp;
  final _name = TextEditingController();
  final _email = TextEditingController();
  final _password = TextEditingController();
  final _passwordFocus = FocusNode();
  bool _showPassword = false;
  bool _busy = false;
  bool _slow = false;
  Timer? _slowTimer;
  String? _error;
  (StatusKind, String)? _notice;

  @override
  void initState() {
    super.initState();
    if (widget.notice != null) _notice = (StatusKind.warn, widget.notice!);
  }

  @override
  void dispose() {
    _slowTimer?.cancel();
    _name.dispose();
    _email.dispose();
    _password.dispose();
    _passwordFocus.dispose();
    super.dispose();
  }

  void _switchTo(bool signUp) {
    if (_busy || signUp == _signUp) return;
    setState(() {
      _signUp = signUp;
      _error = null;
      _notice = null;
    });
  }

  Future<void> _submit() async {
    final services = Services.of(context);
    final email = _email.text.trim(), password = _password.text, name = _name.text.trim();
    final problem = email.isEmpty
        ? 'Enter your email address.'
        : password.isEmpty
            ? 'Enter your password.'
            : _signUp && password.length < 8
                ? 'Choose a password of at least 8 characters.'
                : null;
    if (problem != null) {
      setState(() => _error = problem);
      return;
    }
    FocusScope.of(context).unfocus();
    setState(() {
      _busy = true;
      _error = null;
      _notice = null;
    });
    _slowTimer = Timer(ApiClient.slowAfter, () {
      if (mounted) setState(() => _slow = true);
    });
    final signUp = _signUp;
    var retypePassword = false;
    try {
      if (signUp) {
        await services.auth.signUp(email, password);
      } else {
        await services.auth.signIn(email, password);
      }
      await _finish(services, signUp ? name : '');
      unawaited(services.push.afterSignIn(services.api));
      if (!mounted) return;
      if (widget.returnWhenDone) {
        Navigator.of(context).pop(true);
      } else {
        Go.myCases(context, welcome: signUp);
      }
    } on AuthException catch (e) {
      if (!mounted) return;
      setState(() {
        if (e.code == 'EMAIL_EXISTS') {
          _signUp = false; // the account is there: offer sign-in, email filled in
          _notice = (StatusKind.warn, e.message);
        } else {
          _error = e.message;
        }
        if (e.wrongCredentials) {
          _password.clear();
          retypePassword = true;
        }
      });
    } on _DoctorAccount {
      if (mounted) setState(() => _error = 'This is a dermatologist account. Please use the clinician login on the website.');
    } on NetworkException {
      await services.auth.signOut();
      if (mounted) setState(() => _error = 'Could not reach SkinSort. Check your connection and try again.');
    } on ApiException catch (e) {
      await services.auth.signOut();
      if (mounted) {
        setState(() => _error = e.statusCode == 503
            ? 'SkinSort cannot check sign-ins right now. Please try again shortly.'
            : 'Could not set up your account. Please try again.');
      }
    } finally {
      _slowTimer?.cancel();
      if (mounted) {
        setState(() {
          _busy = false;
          _slow = false;
        });
        // the field takes focus again only once it is enabled (after this frame)
        if (retypePassword) {
          WidgetsBinding.instance.addPostFrameCallback((_) {
            if (mounted) _passwordFocus.requestFocus();
          });
        }
      }
    }
  }

  /// Make sure the server has the patient's account record (as account.html does).
  Future<void> _finish(AppServices services, String name) async {
    final me = await services.api.me();
    if (me.isDoctor) {
      await services.auth.signOut();
      throw const _DoctorAccount();
    }
    if (me.registered && name.isEmpty) return;
    await services.api.register(name: name);
  }

  Future<void> _forgot() async {
    final services = Services.of(context);
    final email = _email.text.trim();
    if (email.isEmpty) {
      setState(() => _notice = (StatusKind.warn, 'Enter your email above, then tap “Forgot your password?” again.'));
      return;
    }
    setState(() => _notice = null);
    try {
      await services.auth.sendPasswordReset(email);
      if (mounted) {
        setState(() => _notice =
            (StatusKind.ok, 'If there is an account for $email, we have emailed a link to reset the password.'));
      }
    } on AuthException catch (e) {
      if (mounted) setState(() => _notice = (StatusKind.bad, e.message));
    }
  }

  @override
  Widget build(BuildContext context) {
    final text = Theme.of(context).textTheme;
    final enabled = Services.of(context).auth.enabled;
    return AnnotatedRegion<SystemUiOverlayStyle>(
      value: SystemUiOverlayStyle.dark,
      child: Scaffold(
        appBar: AppBar(
          leading: Navigator.of(context).canPop()
              ? IconButton(
                  tooltip: widget.returnWhenDone ? 'Close' : 'Back',
                  icon: Icon(widget.returnWhenDone ? Icons.close_rounded : Icons.arrow_back_rounded),
                  onPressed: () => Navigator.of(context).maybePop(),
                )
              : null,
          title: const Brand(size: 19),
        ),
        extendBodyBehindAppBar: true,
        body: AquaBackground(
          child: SafeArea(
            child: SingleChildScrollView(
              keyboardDismissBehavior: ScrollViewKeyboardDismissBehavior.onDrag,
              padding: const EdgeInsets.fromLTRB(20, 12, 20, 24),
              child: AutofillGroup(
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.stretch,
                  children: [
                    Reveal(
                      child: Text(_signUp ? 'Create your free account' : 'Welcome back', style: text.headlineMedium),
                    ),
                    const SizedBox(height: 6),
                    Reveal(
                      delay: const Duration(milliseconds: 60),
                      child: Text(
                        _signUp
                            ? 'One account keeps all your photos together, so you can follow each one to review.'
                            : 'Sign in to send a photo and follow your cases.',
                        style: text.bodyMedium?.copyWith(color: SkinColors.muted),
                      ),
                    ),
                    const SizedBox(height: 20),
                    Reveal(delay: const Duration(milliseconds: 120), child: _card(context, enabled)),
                    const SizedBox(height: 18),
                    const ProjectNote(),
                  ],
                ),
              ),
            ),
          ),
        ),
      ),
    );
  }

  Widget _card(BuildContext context, bool enabled) {
    return GlassCard(
      radius: 28,
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          _Tabs(signUp: _signUp, onChanged: _switchTo),
          const SizedBox(height: 18),
          if (!enabled) ...[
            const StatusBox(
                kind: StatusKind.warn,
                title: 'Patient accounts are not set up in this build (no Firebase API key). See the README.'),
            const SizedBox(height: 14),
          ],
          if (_notice != null) ...[
            StatusBox(kind: _notice!.$1, title: _notice!.$2),
            const SizedBox(height: 14),
          ],
          AnimatedSize(
            duration: const Duration(milliseconds: 250),
            curve: Curves.easeOut,
            alignment: Alignment.topCenter,
            child: _signUp
                ? Padding(
                    padding: const EdgeInsets.only(bottom: 14),
                    child: _Field(
                      label: 'Your name',
                      hint: 'Optional. Shown to the clinic with your cases.',
                      child: TextField(
                        key: const Key('name'),
                        controller: _name,
                        enabled: !_busy,
                        maxLength: 80,
                        textCapitalization: TextCapitalization.words,
                        textInputAction: TextInputAction.next,
                        autofillHints: const [AutofillHints.name],
                        decoration: const InputDecoration(counterText: ''),
                      ),
                    ),
                  )
                : const SizedBox(width: double.infinity),
          ),
          _Field(
            label: 'Email',
            child: TextField(
              key: const Key('email'),
              controller: _email,
              enabled: !_busy,
              keyboardType: TextInputType.emailAddress,
              autocorrect: false,
              textInputAction: TextInputAction.next,
              autofillHints: [_signUp ? AutofillHints.email : AutofillHints.username],
              onSubmitted: (_) => _passwordFocus.requestFocus(),
            ),
          ),
          const SizedBox(height: 14),
          _Field(
            label: 'Password',
            labelNote: _signUp ? '(at least 8 characters)' : null,
            child: TextField(
              key: const Key('password'),
              controller: _password,
              focusNode: _passwordFocus,
              enabled: !_busy,
              obscureText: !_showPassword,
              autocorrect: false,
              enableSuggestions: false,
              textInputAction: TextInputAction.done,
              autofillHints: [_signUp ? AutofillHints.newPassword : AutofillHints.password],
              onSubmitted: (_) => _submit(),
              decoration: InputDecoration(
                suffixIcon: Padding(
                  padding: const EdgeInsets.only(right: 4),
                  child: TextButton(
                    onPressed: () => setState(() => _showPassword = !_showPassword),
                    child: Text(_showPassword ? 'Hide' : 'Show',
                        semanticsLabel: _showPassword ? 'Hide password' : 'Show password'),
                  ),
                ),
              ),
            ),
          ),
          if (_error != null) ...[
            const SizedBox(height: 14),
            StatusBox(key: const Key('auth-error'), kind: StatusKind.bad, title: _error!),
          ],
          const SizedBox(height: 18),
          PrimaryButton(
            key: const Key('auth-submit'),
            label: _signUp ? 'Create account' : 'Sign in',
            busy: _busy,
            busyLabel: _slow
                ? 'Waking up the server…'
                : _signUp
                    ? 'Creating your account…'
                    : 'Signing in…',
            onPressed: enabled ? _submit : null,
          ),
          if (_slow) ...[
            const SizedBox(height: 8),
            Text('The first request after a quiet spell can take up to a minute.',
                textAlign: TextAlign.center, style: Theme.of(context).textTheme.bodySmall),
          ],
          const SizedBox(height: 6),
          if (_signUp)
            Padding(
              padding: const EdgeInsets.only(top: 6),
              child: Text('We will email you a link to confirm your address.',
                  textAlign: TextAlign.center, style: Theme.of(context).textTheme.bodySmall),
            )
          else
            Center(
              child: TextButton(
                onPressed: _busy || !enabled ? null : _forgot,
                child: const Text('Forgot your password?'),
              ),
            ),
          const SizedBox(height: 12),
          const Divider(),
          const SizedBox(height: 12),
          const Row(children: [
            Icon(Icons.lock_outline_rounded, size: 16, color: SkinColors.muted),
            SizedBox(width: 6),
            Expanded(
              child: Text('Your photos stay private: only you and the clinic’s dermatologists see them.',
                  style: TextStyle(fontSize: 12.5, color: SkinColors.muted, height: 1.4)),
            ),
          ]),
          const SizedBox(height: 8),
          const Row(children: [
            Icon(Icons.medical_services_outlined, size: 16, color: SkinColors.muted),
            SizedBox(width: 6),
            Expanded(
              child: Text('Dermatologist? Please use the clinician login on the website.',
                  style: TextStyle(fontSize: 12.5, color: SkinColors.muted, height: 1.4)),
            ),
          ]),
        ],
      ),
    );
  }
}

class _DoctorAccount implements Exception {
  const _DoctorAccount();
}

/// "Sign in | Create account", as the website's pill tabs.
class _Tabs extends StatelessWidget {
  const _Tabs({required this.signUp, required this.onChanged});

  final bool signUp;
  final ValueChanged<bool> onChanged;

  @override
  Widget build(BuildContext context) {
    Widget tab(String label, bool forSignUp) {
      final selected = signUp == forSignUp;
      return Expanded(
        child: Semantics(
          button: true,
          selected: selected,
          child: GestureDetector(
            key: Key(forSignUp ? 'tab-signup' : 'tab-signin'),
            behavior: HitTestBehavior.opaque,
            onTap: () => onChanged(forSignUp),
            child: AnimatedContainer(
              duration: const Duration(milliseconds: 220),
              curve: Curves.easeOut,
              height: 44,
              alignment: Alignment.center,
              decoration: BoxDecoration(
                color: selected ? SkinColors.primary : Colors.transparent,
                borderRadius: BorderRadius.circular(999),
                boxShadow: selected ? glow(SkinColors.primary, y: 10, blur: 22, spread: -12) : const [],
              ),
              child: Text(label,
                  style: TextStyle(
                    fontWeight: FontWeight.w700,
                    fontSize: 15,
                    color: selected ? Colors.white : SkinColors.muted,
                  )),
            ),
          ),
        ),
      );
    }

    return Container(
      padding: const EdgeInsets.all(4),
      decoration: BoxDecoration(
        color: Colors.white,
        borderRadius: BorderRadius.circular(999),
        border: Border.all(color: SkinColors.line),
      ),
      child: Row(children: [tab('Sign in', false), const SizedBox(width: 4), tab('Create account', true)]),
    );
  }
}

class _Field extends StatelessWidget {
  const _Field({required this.label, required this.child, this.hint, this.labelNote});

  final String label;
  final String? hint;
  final String? labelNote;
  final Widget child;

  @override
  Widget build(BuildContext context) {
    return Column(crossAxisAlignment: CrossAxisAlignment.stretch, children: [
      Text.rich(TextSpan(children: [
        TextSpan(text: label, style: const TextStyle(fontWeight: FontWeight.w600, fontSize: 15)),
        if (labelNote != null)
          TextSpan(text: '  $labelNote', style: const TextStyle(color: SkinColors.muted, fontSize: 13)),
      ])),
      if (hint != null) ...[
        const SizedBox(height: 2),
        Text(hint!, style: Theme.of(context).textTheme.bodySmall),
      ],
      const SizedBox(height: 6),
      child,
    ]);
  }
}
