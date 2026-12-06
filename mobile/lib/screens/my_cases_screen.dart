import 'dart:async';

import 'package:flutter/material.dart';
import 'package:flutter/services.dart';

import '../api/api_client.dart';
import '../api/models.dart';
import '../app.dart';
import '../auth/auth_client.dart';
import '../services.dart';
import '../theme.dart';
import '../widgets/case_card.dart';
import '../widgets/common.dart';
import 'send_photo_screen.dart';

/// Home after sign-in: every photo the patient has sent and where it stands.
class MyCasesScreen extends StatefulWidget {
  const MyCasesScreen({super.key, this.welcome = false});

  /// Just created the account: say it is ready.
  final bool welcome;

  @override
  State<MyCasesScreen> createState() => _MyCasesScreenState();
}

class _MyCasesScreenState extends State<MyCasesScreen> with WidgetsBindingObserver {
  List<PatientCase>? _cases;
  Me? _me;
  String? _error;
  bool _loading = false;
  bool _slow = false;
  late bool _welcome = widget.welcome;
  bool _resending = false;
  bool _resent = false;
  final _photos = <String, Future<Uint8List?>>{};
  final _consentBusy = <String>{};
  final _consentFailed = <String>{};
  Timer? _poll;
  bool _started = false;

  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addObserver(this);
    // like the website: look again every minute while the list is open
    _poll = Timer.periodic(const Duration(minutes: 1), (_) => _load(quiet: true));
  }

  @override
  void didChangeDependencies() {
    super.didChangeDependencies();
    if (!_started) {
      _started = true;
      _load();
    }
  }

  @override
  void dispose() {
    WidgetsBinding.instance.removeObserver(this);
    _poll?.cancel();
    super.dispose();
  }

  @override
  void didChangeAppLifecycleState(AppLifecycleState state) {
    if (state == AppLifecycleState.resumed) _load(quiet: true);
  }

  /// [quiet]: a background refresh; problems are only shown if nothing is on screen yet.
  Future<void> _load({bool quiet = false}) async {
    if (_loading) return;
    final api = Services.of(context).api;
    setState(() {
      _loading = true;
      if (!quiet) _error = null;
    });
    final slowTimer = Timer(ApiClient.slowAfter, () {
      if (mounted) setState(() => _slow = true);
    });
    try {
      final me = await _account(api);
      final cases = await api.myCases();
      if (!mounted) return;
      setState(() {
        _me = me ?? _me;
        _cases = cases;
        _error = null;
      });
    } on AuthException catch (e) {
      if (!mounted) return;
      if (e.signedOut) {
        Go.signInAgain(context);
        return;
      }
      _showError(e.message, quiet);
    } on NetworkException {
      _showError('Could not reach SkinSort. Check your connection, then pull down to try again.', quiet);
    } on ApiException {
      _showError('Could not load your cases. Please try again.', quiet);
    } finally {
      slowTimer.cancel();
      if (mounted) {
        setState(() {
          _loading = false;
          _slow = false;
        });
      }
    }
  }

  /// Who is signed in. Renews the token while the email is unconfirmed, so the banner goes as
  /// soon as the patient has clicked the link. Registers the account if that never happened.
  Future<Me?> _account(ApiClient api) async {
    try {
      var me = await api.me(freshToken: _me != null && !_me!.emailVerified);
      if (!me.registered) me = await api.register();
      return me;
    } on ApiException {
      return null; // the list can still load
    }
  }

  void _showError(String message, bool quiet) {
    if (!mounted || (quiet && _cases != null)) return;
    setState(() => _error = message);
  }

  Future<Uint8List?> _photo(PatientCase c) => _photos.putIfAbsent(c.caseId, () async {
        try {
          return await Services.of(context).api.casePhoto(c.photoUrl);
        } on Exception {
          _photos.removeWhere((id, _) => id == c.caseId); // try again on the next refresh
          return null;
        }
      });

  /// "Stop using it" / "Allow it". On success the card shows the server's answer; on an error
  /// the old value stays and the card says so.
  Future<void> _toggleConsent(PatientCase c) async {
    final api = Services.of(context).api;
    setState(() {
      _consentBusy.add(c.caseId);
      _consentFailed.remove(c.caseId);
    });
    try {
      final updated = await api.setTrainingConsent(c.caseId, training: !c.consentTraining);
      if (!mounted) return;
      setState(() => _cases = [for (final x in _cases ?? const <PatientCase>[]) x.caseId == c.caseId ? updated : x]);
    } on AuthException catch (e) {
      if (!mounted) return;
      if (e.signedOut) {
        Go.signInAgain(context);
        return;
      }
      setState(() => _consentFailed.add(c.caseId));
    } on Exception {
      if (mounted) setState(() => _consentFailed.add(c.caseId));
    } finally {
      if (mounted) setState(() => _consentBusy.remove(c.caseId));
    }
  }

  Future<void> _resend() async {
    setState(() => _resending = true);
    try {
      await Services.of(context).auth.resendVerification();
      if (mounted) setState(() => _resent = true);
    } on AuthException catch (e) {
      if (mounted) toast(context, e.message);
    } finally {
      if (mounted) setState(() => _resending = false);
    }
  }

  Future<void> _sendPhoto() async {
    await Navigator.of(context).push(MaterialPageRoute<bool>(builder: (_) => const SendPhotoScreen()));
    if (mounted) {
      setState(() => _welcome = false);
      await _load();
    }
  }

  void _openPhoto(String caseId, Uint8List bytes) {
    Navigator.of(context).push(MaterialPageRoute<void>(
      fullscreenDialog: true,
      builder: (_) => PhotoViewer(caseId: caseId, bytes: bytes),
    ));
  }

  Future<void> _openAccount() async {
    final services = Services.of(context);
    final me = _me;
    final email = me?.email ?? services.auth.current?.email ?? '';
    final signOut = await showModalBottomSheet<bool>(
      context: context,
      builder: (context) => SafeArea(
        child: Padding(
          padding: const EdgeInsets.fromLTRB(24, 0, 24, 16),
          child: Column(mainAxisSize: MainAxisSize.min, crossAxisAlignment: CrossAxisAlignment.stretch, children: [
            Row(children: [
              _Avatar(name: me?.name, email: email, size: 52),
              const SizedBox(width: 14),
              Expanded(
                child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
                  Text((me?.name ?? '').isNotEmpty ? me!.name! : 'Your account',
                      style: const TextStyle(fontSize: 18, fontWeight: FontWeight.w800, letterSpacing: -0.4)),
                  Text(email, style: Theme.of(context).textTheme.bodySmall, overflow: TextOverflow.ellipsis),
                ]),
              ),
            ]),
            const SizedBox(height: 18),
            const StatusBox(
              kind: StatusKind.info,
              title: 'Only you and the clinic’s dermatologists can see your photos.',
            ),
            const SizedBox(height: 18),
            OutlinedButton.icon(
              key: const Key('sign-out'),
              style: OutlinedButton.styleFrom(foregroundColor: SkinColors.bad),
              onPressed: () => Navigator.of(context).pop(true),
              icon: const Icon(Icons.logout_rounded),
              label: const Text('Sign out'),
            ),
          ]),
        ),
      ),
    );
    if (signOut != true || !mounted) return;
    await services.push.beforeSignOut(services.api);
    await services.auth.signOut();
    if (mounted) Go.welcome(context);
  }

  @override
  Widget build(BuildContext context) {
    final text = Theme.of(context).textTheme;
    final cases = _cases;
    final me = _me;
    final email = me?.email ?? Services.of(context).auth.current?.email ?? '';
    final topInset = MediaQuery.paddingOf(context).top;
    return AnnotatedRegion<SystemUiOverlayStyle>(
      value: SystemUiOverlayStyle.dark,
      child: Scaffold(
        floatingActionButton: cases == null || cases.isEmpty
            ? null
            : Reveal(
                delay: const Duration(milliseconds: 300),
                child: DecoratedBox(
                  decoration: BoxDecoration(
                    borderRadius: BorderRadius.circular(999),
                    boxShadow: glow(SkinColors.primary, y: 14, blur: 30, spread: -10),
                  ),
                  child: FloatingActionButton.extended(
                    key: const Key('fab-send'),
                    onPressed: _sendPhoto,
                    elevation: 0,
                    highlightElevation: 0,
                    backgroundColor: SkinColors.primary,
                    foregroundColor: Colors.white,
                    shape: const StadiumBorder(),
                    icon: const Icon(Icons.add_a_photo_outlined),
                    label: const Text('Send a photo', style: TextStyle(fontWeight: FontWeight.w700, fontSize: 16)),
                  ),
                ),
              ),
        body: AquaBackground(
          child: RefreshIndicator(
            color: SkinColors.primary,
            edgeOffset: topInset + kToolbarHeight,
            onRefresh: _load,
            child: CustomScrollView(
              physics: const AlwaysScrollableScrollPhysics(),
              slivers: [
                SliverAppBar(
                  pinned: true,
                  backgroundColor: const Color(0xF7FFFFFF), // nearly opaque: the list scrolls under it
                  title: const Brand(size: 19),
                  actions: [
                    Padding(
                      padding: const EdgeInsets.only(right: 12),
                      child: IconButton(
                        key: const Key('account'),
                        tooltip: 'Account and sign out',
                        onPressed: _openAccount,
                        icon: _Avatar(name: me?.name, email: email, size: 36),
                      ),
                    ),
                  ],
                  bottom: const PreferredSize(
                      preferredSize: Size.fromHeight(1), child: Divider(color: SkinColors.glassEdge)),
                ),
                SliverPadding(
                  padding: const EdgeInsets.fromLTRB(16, 20, 16, 120),
                  sliver: SliverList.list(children: [
                    Reveal(child: Text('My cases', style: text.headlineMedium)),
                    const SizedBox(height: 6),
                    Reveal(
                      delay: const Duration(milliseconds: 60),
                      child: Text(
                        (me?.name ?? '').isNotEmpty
                            ? 'Hello ${me!.name}. Every photo you have sent is here. A dermatologist reviews each one, and the clinic contacts you about next steps.'
                            : 'Every photo you have sent. A dermatologist reviews each one, and the clinic contacts you about next steps.',
                        style: text.bodyMedium?.copyWith(color: SkinColors.muted),
                      ),
                    ),
                    const SizedBox(height: 18),
                    if (_welcome) ...[
                      StatusBox(
                        kind: StatusKind.ok,
                        title: 'Your account is ready. Photos you send will appear here.',
                        action: _LinkButton(label: 'OK', onTap: () => setState(() => _welcome = false)),
                      ),
                      const SizedBox(height: 12),
                    ],
                    if (me != null && (me.email ?? '').isNotEmpty && !me.emailVerified) ...[
                      StatusBox(
                        key: const Key('verify-banner'),
                        kind: StatusKind.warn,
                        title: 'Please confirm your email address: we sent a link to ${me.email}.',
                        action: _resent
                            ? const Padding(
                                padding: EdgeInsets.symmetric(vertical: 6),
                                child: Text('Sent. Check your inbox.',
                                    style: TextStyle(color: SkinColors.warn, fontWeight: FontWeight.w700)),
                              )
                            : _LinkButton(
                                key: const Key('resend'),
                                label: _resending ? 'Sending…' : 'Send it again',
                                onTap: _resending ? null : _resend,
                              ),
                      ),
                      const SizedBox(height: 12),
                    ],
                    if (_error != null) ...[
                      StatusBox(
                        kind: StatusKind.bad,
                        title: _error!,
                        action: _LinkButton(label: 'Try again', onTap: _load),
                      ),
                      const SizedBox(height: 12),
                    ],
                    if (cases == null && _error == null) ...[
                      const _LoadingCard(),
                      const SizedBox(height: 12),
                      const _LoadingCard(),
                      if (_slow) ...[
                        const SizedBox(height: 14),
                        Text('Waking up the server. The first request after a quiet spell can take up to a minute.',
                            textAlign: TextAlign.center, style: text.bodySmall),
                      ],
                    ] else if (cases != null && cases.isEmpty)
                      Reveal(child: _EmptyState(onSend: _sendPhoto))
                    else if (cases != null)
                      for (final (i, c) in cases.indexed)
                        Padding(
                          padding: const EdgeInsets.only(bottom: 12),
                          child: Reveal(
                            key: ValueKey(c.caseId),
                            delay: Duration(milliseconds: 60 * i.clamp(0, 6)),
                            child: CaseCard(
                              item: c,
                              photo: _photo(c),
                              onOpenPhoto: (bytes) => _openPhoto(c.caseId, bytes),
                              onToggleConsent: () => _toggleConsent(c),
                              consentBusy: _consentBusy.contains(c.caseId),
                              consentError: _consentFailed.contains(c.caseId),
                            ),
                          ),
                        ),
                    const SizedBox(height: 14),
                    const SafetyNote(),
                  ]),
                ),
              ],
            ),
          ),
        ),
      ),
    );
  }
}

class _Avatar extends StatelessWidget {
  const _Avatar({required this.name, required this.email, this.size = 36});

  final String? name;
  final String email;
  final double size;

  @override
  Widget build(BuildContext context) {
    final source = (name ?? '').trim().isNotEmpty ? name!.trim() : email.trim();
    final letter = source.isEmpty ? '?' : source.characters.first.toUpperCase();
    return Container(
      width: size,
      height: size,
      alignment: Alignment.center,
      decoration: const BoxDecoration(
        shape: BoxShape.circle,
        gradient: LinearGradient(colors: [SkinColors.sky, SkinColors.primary], begin: Alignment.topLeft, end: Alignment.bottomRight),
      ),
      child: Text(letter,
          style: TextStyle(color: Colors.white, fontWeight: FontWeight.w800, fontSize: size * 0.42)),
    );
  }
}

class _LinkButton extends StatelessWidget {
  const _LinkButton({super.key, required this.label, required this.onTap});

  final String label;
  final VoidCallback? onTap;

  @override
  Widget build(BuildContext context) {
    return Semantics(
      button: true,
      child: GestureDetector(
        behavior: HitTestBehavior.opaque,
        onTap: onTap,
        child: Padding(
          padding: const EdgeInsets.symmetric(vertical: 6),
          child: Text(label,
              style: TextStyle(
                fontWeight: FontWeight.w700,
                decoration: TextDecoration.underline,
                color: onTap == null ? SkinColors.muted : SkinColors.ink,
              )),
        ),
      ),
    );
  }
}

class _EmptyState extends StatelessWidget {
  const _EmptyState({required this.onSend});

  final VoidCallback onSend;

  @override
  Widget build(BuildContext context) {
    return DashedBorder(
      radius: 26,
      child: Padding(
        padding: const EdgeInsets.fromLTRB(24, 32, 24, 28),
        child: Column(children: [
          Container(
            width: 64,
            height: 64,
            decoration: BoxDecoration(
              shape: BoxShape.circle,
              gradient: const LinearGradient(colors: [SkinColors.sky, SkinColors.primary]),
              boxShadow: glow(SkinColors.primary, y: 12, blur: 26, spread: -10),
            ),
            child: const Icon(Icons.photo_camera_outlined, color: Colors.white, size: 30),
          ),
          const SizedBox(height: 16),
          const Text('You have not sent a photo yet.',
              textAlign: TextAlign.center, style: TextStyle(fontSize: 17, fontWeight: FontWeight.w700)),
          const SizedBox(height: 6),
          Text('Send one and it appears here, with its status, until a dermatologist has reviewed it.',
              textAlign: TextAlign.center, style: Theme.of(context).textTheme.bodySmall),
          const SizedBox(height: 18),
          PrimaryButton(
              key: const Key('empty-send'),
              label: 'Send a photo',
              icon: Icons.add_a_photo_outlined,
              expand: false,
              onPressed: onSend),
        ]),
      ),
    );
  }
}

/// A placeholder card while the list loads.
class _LoadingCard extends StatelessWidget {
  const _LoadingCard();

  @override
  Widget build(BuildContext context) {
    Widget bar(double width, {double height = 12}) => Container(
          width: width,
          height: height,
          decoration: BoxDecoration(color: SkinColors.line, borderRadius: BorderRadius.circular(6)),
        );
    return Semantics(
      label: 'Loading your cases',
      child: GlassCard(
        radius: 22,
        padding: const EdgeInsets.all(14),
        child: Row(children: [
          Container(
            width: 88,
            height: 88,
            decoration: BoxDecoration(color: SkinColors.accentSoft, borderRadius: BorderRadius.circular(14)),
          ),
          const SizedBox(width: 14),
          Expanded(
            child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
              bar(150, height: 22),
              const SizedBox(height: 12),
              bar(120),
              const SizedBox(height: 8),
              bar(90),
            ]),
          ),
        ]),
      ),
    );
  }
}
