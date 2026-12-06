import 'dart:async';

import 'package:flutter/material.dart';
import 'package:flutter/services.dart';

import '../api/api_client.dart';
import '../api/models.dart';
import '../app.dart';
import '../auth/auth_client.dart';
import '../photo_picker.dart';
import '../questions.dart';
import '../services.dart';
import '../theme.dart';
import '../widgets/answers.dart';
import '../widgets/common.dart';

/// Send a photo (the website's /submit): photo and photo check, six questions, about you, then a
/// review step, POST /cases, and the done screen with the reference.
class SendPhotoScreen extends StatefulWidget {
  const SendPhotoScreen({super.key});

  @override
  State<SendPhotoScreen> createState() => _SendPhotoScreenState();
}

enum _Stage { form, review, done }

enum _PhotoState { none, checking, ok, problems, unreadable }

const _maxBytes = 10 * 1024 * 1024;

class _SendPhotoScreenState extends State<SendPhotoScreen> {
  _Stage _stage = _Stage.form;

  PickedPhoto? _photo;
  _PhotoState _photoState = _PhotoState.none;
  String _photoTitle = '';
  List<String> _problems = const [];
  bool _checkFailed = false;
  bool _override = false;
  int _checkRun = 0;
  bool _checkSlow = false;

  final Map<String, String> _answers = {for (final q in questions) q.field: ''};
  String _sex = '';
  final _age = TextEditingController();
  String? _formError;

  /// "Help improve SkinSort": opt-in, unticked by default, kept when the patient goes back to
  /// change an answer.
  bool _consent = false;

  bool _sending = false;
  bool _sendSlow = false;
  String? _sendError;
  bool _signedOut = false;
  String? _caseId;

  final _scroll = ScrollController();
  final _photoPanel = GlobalKey();

  @override
  void dispose() {
    _age.dispose();
    _scroll.dispose();
    super.dispose();
  }

  bool get _photoReady => _photoState == _PhotoState.ok || (_photoState == _PhotoState.problems && _override);
  int get _answered => QuestionsPanel.answeredCount(_answers);
  bool get _dirty => _photo != null || _answered > 0 || _sex.isNotEmpty || _age.text.isNotEmpty;

  String get _hint => switch (_photoState) {
        _PhotoState.none => 'Add a photo to continue.',
        _PhotoState.checking => 'Checking your photo…',
        _PhotoState.problems when !_override => 'Retake the photo, or tick “Send this photo anyway”.',
        _PhotoState.unreadable => 'Choose a JPEG or PNG photo to continue.',
        _ => 'You’ll see everything once more before sending.',
      };

  // ---------- photo ----------

  Future<void> _pick({required bool camera}) async {
    final picker = Services.of(context).picker;
    try {
      final picked = await picker.pick(camera: camera);
      if (picked != null && mounted) await _usePhoto(picked);
    } on CameraUnavailable {
      if (mounted) toast(context, 'The camera is not available here. Choose a photo from the gallery instead.');
    } on Exception {
      if (mounted) toast(context, 'Could not open that photo. Please try another one.');
    }
  }

  Future<void> _usePhoto(PickedPhoto photo) async {
    final run = ++_checkRun;
    setState(() {
      _photo = photo;
      _override = false;
      _problems = const [];
      _checkFailed = false;
      _formError = null;
    });
    if (photo.bytes.length > _maxBytes) {
      return _setPhoto(_PhotoState.unreadable, 'That photo is larger than 10 MB. Please choose a smaller one.');
    }
    if (!isJpegOrPng(photo.bytes)) {
      return _setPhoto(_PhotoState.unreadable, 'Please choose a JPEG or PNG photo.');
    }
    _setPhoto(_PhotoState.checking, 'Checking the photo…');
    final api = Services.of(context).api;
    final slow = Timer(ApiClient.slowAfter, () {
      if (mounted && run == _checkRun) setState(() => _checkSlow = true);
    });
    try {
      final result = await api.checkPhoto(photo.bytes, filename: photo.name);
      if (!mounted || run != _checkRun) return;
      if (result.ok) {
        _setPhoto(_PhotoState.ok, 'The photo looks clear.');
      } else {
        _setPhoto(_PhotoState.problems, 'Please retake the photo if you can:', result.problems);
      }
    } on NetworkException {
      if (!mounted || run != _checkRun) return;
      _checkFailed = true;
      _setPhoto(_PhotoState.problems, 'We could not check this photo.',
          const ['Could not reach SkinSort. Check your connection and try again, or send it anyway.']);
    } on ApiException catch (e) {
      if (!mounted || run != _checkRun) return;
      _setPhoto(
          _PhotoState.unreadable,
          e.statusCode == 413
              ? 'That photo is larger than 10 MB. Please choose a smaller one.'
              : 'We could not read that photo. Please choose a JPEG or PNG.');
    } finally {
      slow.cancel();
      if (mounted && run == _checkRun) setState(() => _checkSlow = false);
    }
  }

  void _setPhoto(_PhotoState state, String title, [List<String> problems = const []]) {
    setState(() {
      _photoState = state;
      _photoTitle = title;
      _problems = problems;
    });
  }

  void _clearPhoto() {
    _checkRun++;
    setState(() {
      _photo = null;
      _photoState = _PhotoState.none;
      _problems = const [];
      _override = false;
      _checkFailed = false;
    });
    // the photo area is now shorter: bring its buttons back into view
    WidgetsBinding.instance.addPostFrameCallback((_) {
      final panel = _photoPanel.currentContext;
      if (panel == null || !mounted) return;
      Scrollable.ensureVisible(panel,
          alignment: 0.02,
          duration: reduceMotion(context) ? Duration.zero : const Duration(milliseconds: 350),
          curve: Curves.easeOutCubic);
    });
  }

  // ---------- review and send ----------

  void _review() {
    final age = _age.text.trim();
    final years = int.tryParse(age);
    if (age.isNotEmpty && (years == null || years < 0 || years > 120)) {
      setState(() => _formError = 'Please enter an age between 0 and 120, or leave it empty.');
      return;
    }
    FocusScope.of(context).unfocus();
    setState(() {
      _formError = null;
      _sendError = null;
      _signedOut = false;
      _stage = _Stage.review;
    });
    _toTop();
  }

  void _toTop() {
    if (_scroll.hasClients) _scroll.jumpTo(0);
  }

  Future<void> _send() async {
    final photo = _photo!;
    final api = Services.of(context).api;
    setState(() {
      _sending = true;
      _sendError = null;
      _signedOut = false;
    });
    final slow = Timer(ApiClient.slowAfter, () {
      if (mounted) setState(() => _sendSlow = true);
    });
    try {
      final caseId = await api.sendCase(CaseDraft(
        photo: photo.bytes,
        filename: photo.name.isEmpty ? 'photo.jpg' : photo.name,
        answers: Map.of(_answers),
        sex: _sex,
        age: _age.text.trim(),
        consentTraining: _consent,
      ));
      unawaited(HapticFeedback.mediumImpact());
      if (!mounted) return;
      setState(() {
        _caseId = caseId;
        _stage = _Stage.done;
      });
      _toTop();
    } on AuthException catch (e) {
      if (!mounted) return;
      setState(() {
        _signedOut = e.signedOut;
        _sendError = e.signedOut ? 'You were signed out, so nothing was sent. Please sign in again, then send it.' : e.message;
      });
    } on NetworkException {
      if (mounted) setState(() => _sendError = 'Could not reach the service. Nothing was sent. Please try again.');
    } on ApiException catch (e) {
      if (!mounted) return;
      setState(() => _sendError = switch (e.statusCode) {
            415 => 'Please send a JPEG or PNG photo.',
            413 => 'That photo is too large. Please choose one under 10 MB.',
            422 => 'One of the answers was not accepted. Please check them and try again.',
            400 => 'We could not read that photo. Please try another one.',
            503 => 'The service is busy. Please try again shortly.',
            _ => 'Something went wrong, so nothing was sent. Please try again.',
          });
    } finally {
      slow.cancel();
      if (mounted) {
        setState(() {
          _sending = false;
          _sendSlow = false;
        });
      }
    }
  }

  Future<void> _signInAgain() async {
    final ok = await Go.signInAndReturn(context);
    if (!ok || !mounted) return;
    setState(() {
      _signedOut = false;
      _sendError = null;
    });
    toast(context, 'Signed in again. Your photo and answers are still here.');
  }

  void _startOver() {
    _checkRun++;
    setState(() {
      _stage = _Stage.form;
      _photo = null;
      _photoState = _PhotoState.none;
      _problems = const [];
      _override = false;
      _checkFailed = false;
      _answers.updateAll((_, _) => '');
      _sex = '';
      _age.clear();
      _consent = false; // a new case starts unticked
      _formError = null;
      _sendError = null;
      _caseId = null;
    });
    _toTop();
  }

  Future<void> _leave() async {
    if (_stage == _Stage.review && !_sending) {
      setState(() => _stage = _Stage.form);
      return;
    }
    if (_sending) return;
    if (_stage == _Stage.done) {
      Navigator.of(context).pop(true);
      return;
    }
    final discard = await showDialog<bool>(
      context: context,
      builder: (context) => AlertDialog(
        title: const Text('Leave without sending?', style: TextStyle(fontWeight: FontWeight.w800)),
        content: const Text('Your photo and answers will not be sent or kept.'),
        actions: [
          TextButton(onPressed: () => Navigator.pop(context, false), child: const Text('Keep going')),
          TextButton(
            style: TextButton.styleFrom(foregroundColor: SkinColors.bad),
            onPressed: () => Navigator.pop(context, true),
            child: const Text('Leave'),
          ),
        ],
      ),
    );
    if (discard == true && mounted) Navigator.of(context).pop(false);
  }

  // ---------- screens ----------

  @override
  Widget build(BuildContext context) {
    final photoDone = _photoState == _PhotoState.ok || _photoState == _PhotoState.problems;
    final done = _stage == _Stage.done;
    final progress = [done || photoDone, done || _answered > 0, done || (photoDone && _answered > 0)];
    return PopScope(
      canPop: _stage == _Stage.form && !_dirty,
      onPopInvokedWithResult: (didPop, _) {
        if (!didPop) _leave();
      },
      child: AnnotatedRegion<SystemUiOverlayStyle>(
        value: SystemUiOverlayStyle.dark,
        child: Scaffold(
          appBar: AppBar(
            backgroundColor: const Color(0xD9FFFFFF),
            leading: IconButton(
              tooltip: _stage == _Stage.review ? 'Back' : 'Close',
              icon: Icon(_stage == _Stage.review ? Icons.arrow_back_rounded : Icons.close_rounded),
              onPressed: () => _stage == _Stage.form && !_dirty ? Navigator.of(context).pop(false) : _leave(),
            ),
            title: Text(switch (_stage) {
              _Stage.form => 'Send a photo',
              _Stage.review => 'Review',
              _Stage.done => 'Sent',
            }),
            bottom: PreferredSize(preferredSize: const Size.fromHeight(14), child: _Progress(done: progress)),
          ),
          bottomNavigationBar: switch (_stage) {
            _Stage.form => _formActions(),
            _Stage.review => _reviewActions(),
            _Stage.done => _doneActions(),
          },
          body: AquaBackground(
            child: AnimatedSwitcher(
              duration: const Duration(milliseconds: 350),
              switchInCurve: Curves.easeOutCubic,
              transitionBuilder: (child, animation) => FadeTransition(
                opacity: animation,
                child: SlideTransition(
                  position: Tween(begin: const Offset(0, 0.03), end: Offset.zero).animate(animation),
                  child: child,
                ),
              ),
              child: KeyedSubtree(
                key: ValueKey(_stage),
                child: switch (_stage) {
                  _Stage.form => _form(),
                  _Stage.review => _reviewView(),
                  _Stage.done => _doneView(),
                },
              ),
            ),
          ),
        ),
      ),
    );
  }

  /// The actions stay at the bottom of the screen, always in reach.
  Widget _actionBar(List<Widget> children) {
    return Container(
      decoration: const BoxDecoration(
        color: Color(0xEBFFFFFF),
        border: Border(top: BorderSide(color: SkinColors.glassEdge)),
        boxShadow: [BoxShadow(color: Color(0x1A10303B), blurRadius: 24, offset: Offset(0, -8), spreadRadius: -12)],
      ),
      child: SafeArea(
        top: false,
        child: Padding(
          padding: const EdgeInsets.fromLTRB(16, 12, 16, 4),
          child: AnimatedSize(
            duration: const Duration(milliseconds: 220),
            alignment: Alignment.bottomCenter,
            child: Column(mainAxisSize: MainAxisSize.min, children: children),
          ),
        ),
      ),
    );
  }

  Widget _formActions() => _actionBar([
        PrimaryButton(
          key: const Key('review'),
          label: 'Review my answers',
          icon: Icons.checklist_rounded,
          onPressed: _photoReady ? _review : null,
        ),
        const SizedBox(height: 6),
        Text(_hint, key: const Key('review-hint'), style: Theme.of(context).textTheme.bodySmall),
        const SizedBox(height: 4),
      ]);

  Widget _reviewActions() => _actionBar([
        if (_sendError != null) ...[
          StatusBox(
            key: const Key('send-error'),
            kind: StatusKind.bad,
            title: _sendError!,
            action: _signedOut ? _TextLink(label: 'Sign in again', onTap: _signInAgain) : null,
          ),
          const SizedBox(height: 10),
        ],
        PrimaryButton(
          key: const Key('send'),
          label: 'Send to a dermatologist',
          icon: Icons.send_rounded,
          busy: _sending,
          busyLabel: _sendSlow ? 'Waking up the server…' : 'Sending…',
          onPressed: _signedOut ? null : _send,
        ),
        if (_sendSlow)
          Padding(
            padding: const EdgeInsets.only(top: 6),
            child: Text('The first request after a quiet spell can take up to a minute.',
                textAlign: TextAlign.center, style: Theme.of(context).textTheme.bodySmall),
          ),
        TextButton.icon(
          key: const Key('edit'),
          onPressed: _sending ? null : () => setState(() => _stage = _Stage.form),
          icon: const Icon(Icons.edit_outlined, size: 18),
          label: const Text('Change something'),
        ),
      ]);

  Widget _doneActions() => _actionBar([
        PrimaryButton(
          key: const Key('go-my-cases'),
          label: 'Go to My cases',
          icon: Icons.inbox_outlined,
          onPressed: () => Navigator.of(context).pop(true),
        ),
        TextButton.icon(
          key: const Key('send-another'),
          onPressed: _startOver,
          icon: const Icon(Icons.add_a_photo_outlined, size: 18),
          label: const Text('Send another photo'),
        ),
      ]);

  Widget _form() {
    final text = Theme.of(context).textTheme;
    return ListView(
      controller: _scroll,
      keyboardDismissBehavior: ScrollViewKeyboardDismissBehavior.onDrag,
      padding: const EdgeInsets.fromLTRB(16, 18, 16, 28),
      children: [
        Reveal(child: Text('Send a photo of your skin concern', style: text.headlineMedium)),
        const SizedBox(height: 8),
        Reveal(
          delay: const Duration(milliseconds: 60),
          child: Text(
            'It takes about two minutes. A dermatologist looks at every case, and the ones that look most urgent are seen first.',
            style: text.bodyMedium?.copyWith(color: SkinColors.muted),
          ),
        ),
        const SizedBox(height: 14),
        Reveal(
          delay: const Duration(milliseconds: 120),
          child: Container(
            padding: const EdgeInsets.all(14),
            decoration: BoxDecoration(
              color: const Color(0x99FFFFFF),
              borderRadius: BorderRadius.circular(18),
              border: Border.all(color: SkinColors.glassEdge),
            ),
            child: Text.rich(
              const TextSpan(children: [
                TextSpan(text: 'This is not a diagnosis. ', style: TextStyle(fontWeight: FontWeight.w700, color: SkinColors.ink)),
                TextSpan(text: 'A dermatologist looks at every photo. You will not see a score or a result here.'),
              ]),
              style: text.bodyMedium?.copyWith(color: SkinColors.muted, fontSize: 14),
            ),
          ),
        ),
        const SizedBox(height: 16),
        Reveal(
          delay: const Duration(milliseconds: 180),
          child: _Panel(
            key: _photoPanel,
            step: 'Step 1 of 3',
            title: 'Photo of the spot',
            child: _photo == null ? _dropzone() : _preview(),
          ),
        ),
        const SizedBox(height: 16),
        Reveal(
          delay: const Duration(milliseconds: 240),
          child: _Panel(
            step: 'Step 2 of 3',
            title: 'About the spot',
            child: QuestionsPanel(
              answers: _answers,
              onChanged: (field, value) => setState(() => _answers[field] = value),
            ),
          ),
        ),
        const SizedBox(height: 16),
        Reveal(
          delay: const Duration(milliseconds: 300),
          child: _Panel(step: 'Step 3 of 3', title: 'About you', titleNote: '(optional)', child: _aboutYou()),
        ),
        if (_formError != null) ...[
          const SizedBox(height: 14),
          StatusBox(kind: StatusKind.bad, title: _formError!),
        ],
        const SizedBox(height: 18),
        const SafetyNote(),
      ],
    );
  }

  Widget _dropzone() {
    return DashedBorder(
      radius: 20,
      color: SkinColors.primary.withValues(alpha: 0.4),
      child: Stack(children: [
        const Positioned.fill(child: IgnorePointer(child: Opacity(opacity: 0.5, child: ScanBeam()))),
        Padding(
          padding: const EdgeInsets.fromLTRB(18, 24, 18, 18),
          child: Column(children: [
            const _Bobbing(child: Icon(Icons.photo_camera_outlined, size: 44, color: SkinColors.primary)),
            const SizedBox(height: 10),
            Text('Get close, use daylight and hold steady. The spot should fill most of the picture.',
                textAlign: TextAlign.center,
                style: Theme.of(context).textTheme.bodyMedium?.copyWith(color: SkinColors.muted)),
            const SizedBox(height: 16),
            PrimaryButton(
              key: const Key('take-photo'),
              label: 'Take a photo',
              icon: Icons.photo_camera_rounded,
              onPressed: () => _pick(camera: true),
            ),
            const SizedBox(height: 10),
            SecondaryButton(
              key: const Key('choose-photo'),
              label: 'Choose from gallery',
              icon: Icons.photo_library_outlined,
              onPressed: () => _pick(camera: false),
            ),
            const SizedBox(height: 10),
            Text('JPEG or PNG, up to 10 MB.', style: Theme.of(context).textTheme.bodySmall),
          ]),
        ),
      ]),
    );
  }

  Widget _preview() {
    final photo = _photo!;
    final kind = switch (_photoState) {
      _PhotoState.ok => StatusKind.ok,
      _PhotoState.unreadable => StatusKind.bad,
      _PhotoState.checking => StatusKind.info,
      _ => StatusKind.warn,
    };
    return Column(crossAxisAlignment: CrossAxisAlignment.stretch, children: [
      Container(
        height: 240,
        decoration: BoxDecoration(
          borderRadius: BorderRadius.circular(20),
          boxShadow: const [
            BoxShadow(color: Colors.white, spreadRadius: 4),
            BoxShadow(color: Color(0x7310303B), offset: Offset(0, 20), blurRadius: 40, spreadRadius: -20),
          ],
        ),
        child: ClipRRect(
          borderRadius: BorderRadius.circular(20),
          child: Stack(fit: StackFit.expand, children: [
            Image.memory(photo.bytes,
                fit: BoxFit.cover,
                cacheWidth: 900,
                gaplessPlayback: true,
                semanticLabel: 'The photo you chose',
                errorBuilder: (_, _, _) => const ColoredBox(
                    color: SkinColors.accentSoft,
                    child: Center(child: Icon(Icons.broken_image_outlined, color: SkinColors.muted, size: 40)))),
            if (_photoState == _PhotoState.checking) const ScanBeam(),
          ]),
        ),
      ),
      const SizedBox(height: 16),
      StatusBox(
        key: const Key('photo-status'),
        kind: kind,
        busy: _photoState == _PhotoState.checking,
        title: _photoState == _PhotoState.checking && _checkSlow
            ? 'Checking the photo… the server is waking up, this can take up to a minute.'
            : _photoTitle,
        items: _problems,
        action: _checkFailed ? _TextLink(label: 'Check again', onTap: () => _usePhoto(photo)) : null,
      ),
      if (_photoState == _PhotoState.problems) ...[
        const SizedBox(height: 6),
        InkWell(
          key: const Key('override'),
          borderRadius: BorderRadius.circular(12),
          onTap: () => setState(() => _override = !_override),
          child: Padding(
            padding: const EdgeInsets.symmetric(vertical: 4),
            child: Row(children: [
              Checkbox(value: _override, onChanged: (v) => setState(() => _override = v ?? false)),
              const Expanded(child: Text('Send this photo anyway', style: TextStyle(fontWeight: FontWeight.w600))),
            ]),
          ),
        ),
      ],
      const SizedBox(height: 6),
      Center(
        child: TextButton.icon(
          key: const Key('retake'),
          onPressed: _clearPhoto,
          icon: const Icon(Icons.refresh_rounded, size: 18),
          label: const Text('Use a different photo', overflow: TextOverflow.ellipsis),
        ),
      ),
    ]);
  }

  Widget _aboutYou() {
    return Column(crossAxisAlignment: CrossAxisAlignment.stretch, children: [
      Text('Used only to help prioritise cases fairly.', style: Theme.of(context).textTheme.bodySmall),
      const SizedBox(height: 14),
      const Text('Sex', style: TextStyle(fontSize: 16, fontWeight: FontWeight.w600)),
      const SizedBox(height: 8),
      ChoicePills(
        key: const Key('sex'),
        options: sexChoices,
        value: _sex,
        equalWidths: false,
        semanticGroup: 'Sex',
        onChanged: (v) => setState(() => _sex = v),
      ),
      const SizedBox(height: 16),
      const Text('Age in years', style: TextStyle(fontSize: 16, fontWeight: FontWeight.w600)),
      const SizedBox(height: 8),
      TextField(
        key: const Key('age'),
        controller: _age,
        keyboardType: TextInputType.number,
        textInputAction: TextInputAction.done,
        inputFormatters: [FilteringTextInputFormatter.digitsOnly, LengthLimitingTextInputFormatter(3)],
        onChanged: (_) => setState(() => _formError = null),
        decoration: InputDecoration(
          hintText: 'e.g. 45',
          suffixIcon: Row(mainAxisSize: MainAxisSize.min, children: [
            _StepButton(icon: Icons.remove_rounded, label: 'Decrease age', onTap: () => _stepAge(-1)),
            const SizedBox(width: 6),
            _StepButton(icon: Icons.add_rounded, label: 'Increase age', onTap: () => _stepAge(1)),
            const SizedBox(width: 8),
          ]),
        ),
      ),
    ]);
  }

  void _stepAge(int by) {
    final current = int.tryParse(_age.text.trim());
    final next = current == null ? 30 : (current + by).clamp(0, 120);
    HapticFeedback.selectionClick();
    setState(() {
      _age.text = '$next';
      _formError = null;
    });
  }

  Widget _reviewView() {
    final photo = _photo!;
    final text = Theme.of(context).textTheme;
    final age = _age.text.trim();
    final rows = [
      for (final q in questions) (q.text, answerText(_answers[q.field])),
      ('Sex', sexText(_sex)),
      ('Age', age.isEmpty ? 'Not given' : '$age years'),
    ];
    return ListView(
      controller: _scroll,
      padding: const EdgeInsets.fromLTRB(16, 18, 16, 28),
      children: [
        Text('Check your answers', style: text.headlineMedium),
        const SizedBox(height: 6),
        Text('This is what the dermatologist will see with your photo. Nothing is sent until you tap Send.',
            style: text.bodyMedium?.copyWith(color: SkinColors.muted)),
        const SizedBox(height: 16),
        GlassCard(
          padding: const EdgeInsets.all(14),
          child: Column(crossAxisAlignment: CrossAxisAlignment.stretch, children: [
            ClipRRect(
              borderRadius: BorderRadius.circular(18),
              child: Image.memory(photo.bytes,
                  height: 210, fit: BoxFit.cover, cacheWidth: 900, semanticLabel: 'The photo you are sending'),
            ),
            const SizedBox(height: 14),
            for (var i = 0; i < rows.length; i += 2)
              Padding(
                padding: const EdgeInsets.only(bottom: 8),
                child: IntrinsicHeight(
                  child: Row(crossAxisAlignment: CrossAxisAlignment.stretch, children: [
                    Expanded(child: Reveal(delay: Duration(milliseconds: 40 * i), child: _SummaryTile(rows[i]))),
                    const SizedBox(width: 8),
                    Expanded(
                        child: Reveal(delay: Duration(milliseconds: 40 * i + 40), child: _SummaryTile(rows[i + 1]))),
                  ]),
                ),
              ),
          ]),
        ),
        const SizedBox(height: 14),
        _ConsentBox(
          value: _consent,
          onChanged: _sending ? null : (v) => setState(() => _consent = v),
        ),
        const SizedBox(height: 14),
        const SafetyNote(),
      ],
    );
  }

  Widget _doneView() {
    final text = Theme.of(context).textTheme;
    final caseId = _caseId ?? '';
    return ListView(
      controller: _scroll,
      padding: const EdgeInsets.fromLTRB(20, 8, 20, 24),
      children: [
        const Center(child: _DoneMark()),
        const SizedBox(height: 8),
        Reveal(
          delay: const Duration(milliseconds: 150),
          child: Text('Thank you, your photo was received',
              textAlign: TextAlign.center, style: text.headlineMedium),
        ),
        const SizedBox(height: 10),
        Reveal(
          delay: const Duration(milliseconds: 220),
          child: Text('A dermatologist will review it. Keep your reference if you need to contact the clinic.',
              textAlign: TextAlign.center, style: text.bodyMedium?.copyWith(color: SkinColors.muted)),
        ),
        const SizedBox(height: 18),
        Reveal(
          delay: const Duration(milliseconds: 300),
          child: Center(child: _ReferencePill(caseId: caseId)),
        ),
        const SizedBox(height: 22),
        Reveal(
          delay: const Duration(milliseconds: 380),
          child: const GlassCard(
            padding: EdgeInsets.all(16),
            child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
              Text('What happens next', style: TextStyle(fontWeight: FontWeight.w800, fontSize: 16)),
              SizedBox(height: 6),
              Text(
                'You can follow it in My cases. When a dermatologist has reviewed it, its status changes to '
                '“Reviewed”, and the clinic contacts you about next steps.',
                style: TextStyle(fontSize: 14.5, height: 1.45, color: SkinColors.muted),
              ),
              SizedBox(height: 12),
              SafetyNote(),
            ]),
          ),
        ),
      ],
    );
  }
}

/// The optional consent to use the case for training, in a soft teal panel (the website's
/// `.consent`). Tapping anywhere on it toggles the box.
class _ConsentBox extends StatelessWidget {
  const _ConsentBox({required this.value, required this.onChanged});

  final bool value;
  final ValueChanged<bool>? onChanged;

  static const title = 'Optional: help improve SkinSort.';
  static const text = 'Allow this photo and my answers, without my name or e-mail, to be used to train the '
      'model after a dermatologist has reviewed my case. My case is reviewed the same way either way, '
      'and I can change this at any time in My cases.';

  @override
  Widget build(BuildContext context) {
    final toggle = onChanged == null ? null : () => onChanged!(!value);
    return Semantics(
      checked: value,
      label: '$title $text',
      excludeSemantics: true,
      onTap: toggle,
      child: Material(
        color: SkinColors.accentSoft,
        shape: RoundedRectangleBorder(
          borderRadius: BorderRadius.circular(16),
          side: BorderSide(color: SkinColors.primary.withValues(alpha: 0.25)),
        ),
        child: InkWell(
          key: const Key('consent-training'),
          borderRadius: BorderRadius.circular(16),
          onTap: toggle,
          child: Padding(
            padding: const EdgeInsets.fromLTRB(6, 8, 14, 12),
            child: Row(crossAxisAlignment: CrossAxisAlignment.start, children: [
              Checkbox(value: value, onChanged: onChanged == null ? null : (v) => onChanged!(v ?? false)),
              const SizedBox(width: 2),
              Expanded(
                child: Padding(
                  padding: const EdgeInsets.only(top: 10),
                  child: Text.rich(
                    const TextSpan(children: [
                      TextSpan(text: '$title ', style: TextStyle(fontWeight: FontWeight.w800)),
                      TextSpan(text: text),
                    ]),
                    style: const TextStyle(fontSize: 14.5, height: 1.45, color: SkinColors.ink),
                  ),
                ),
              ),
            ]),
          ),
        ),
      ),
    );
  }
}

class _Panel extends StatelessWidget {
  const _Panel({super.key, required this.step, required this.title, required this.child, this.titleNote});

  final String step;
  final String title;
  final String? titleNote;
  final Widget child;

  @override
  Widget build(BuildContext context) {
    return GlassCard(
      child: Column(crossAxisAlignment: CrossAxisAlignment.stretch, children: [
        StepLabel(step),
        const SizedBox(height: 4),
        Text.rich(TextSpan(children: [
          TextSpan(text: title),
          if (titleNote != null)
            TextSpan(
                text: '  $titleNote',
                style: const TextStyle(fontSize: 14, fontWeight: FontWeight.w500, color: SkinColors.muted, letterSpacing: 0)),
        ]), style: Theme.of(context).textTheme.titleLarge),
        const SizedBox(height: 14),
        child,
      ]),
    );
  }
}

/// Three bars under the title: photo, questions, ready.
class _Progress extends StatelessWidget {
  const _Progress({required this.done});

  final List<bool> done;

  @override
  Widget build(BuildContext context) {
    return Padding(
      padding: const EdgeInsets.fromLTRB(16, 0, 16, 8),
      child: Row(children: [
        for (final (i, d) in done.indexed) ...[
          if (i > 0) const SizedBox(width: 8),
          Expanded(
            child: AnimatedContainer(
              duration: const Duration(milliseconds: 400),
              height: 6,
              decoration: BoxDecoration(
                borderRadius: BorderRadius.circular(3),
                color: d ? null : SkinColors.line,
                gradient: d ? const LinearGradient(colors: [SkinColors.sky, SkinColors.primary]) : null,
              ),
            ),
          ),
        ],
      ]),
    );
  }
}

class _SummaryTile extends StatelessWidget {
  const _SummaryTile(this.row);

  final (String, String) row;

  @override
  Widget build(BuildContext context) {
    return Container(
      padding: const EdgeInsets.fromLTRB(12, 10, 12, 10),
      decoration: BoxDecoration(
        color: const Color(0xD9FFFFFF),
        borderRadius: BorderRadius.circular(14),
        border: Border.all(color: SkinColors.glassEdge),
        boxShadow: const [BoxShadow(color: Color(0x2610303B), offset: Offset(0, 8), blurRadius: 18, spreadRadius: -12)],
      ),
      child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
        Text(row.$1, style: const TextStyle(fontSize: 12.5, color: SkinColors.muted, height: 1.3)),
        const SizedBox(height: 3),
        Text(row.$2, style: const TextStyle(fontSize: 15, fontWeight: FontWeight.w700)),
      ]),
    );
  }
}

class _StepButton extends StatelessWidget {
  const _StepButton({required this.icon, required this.label, required this.onTap});

  final IconData icon;
  final String label;
  final VoidCallback onTap;

  @override
  Widget build(BuildContext context) {
    return Semantics(
      button: true,
      label: label,
      excludeSemantics: true,
      child: Material(
        color: SkinColors.accentSoft,
        borderRadius: BorderRadius.circular(10),
        child: InkWell(
          borderRadius: BorderRadius.circular(10),
          onTap: onTap,
          child: SizedBox(width: 38, height: 34, child: Icon(icon, size: 20, color: SkinColors.primary)),
        ),
      ),
    );
  }
}

class _TextLink extends StatelessWidget {
  const _TextLink({required this.label, required this.onTap});

  final String label;
  final VoidCallback onTap;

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
              style: const TextStyle(fontWeight: FontWeight.w700, decoration: TextDecoration.underline)),
        ),
      ),
    );
  }
}

/// The camera icon gently bobs, inviting a tap.
class _Bobbing extends StatefulWidget {
  const _Bobbing({required this.child});

  final Widget child;

  @override
  State<_Bobbing> createState() => _BobbingState();
}

class _BobbingState extends State<_Bobbing> with SingleTickerProviderStateMixin {
  late final _controller = AnimationController(vsync: this, duration: const Duration(milliseconds: 1500));

  @override
  void didChangeDependencies() {
    super.didChangeDependencies();
    if (!reduceMotion(context) && !_controller.isAnimating) _controller.repeat(reverse: true);
  }

  @override
  void dispose() {
    _controller.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) => AnimatedBuilder(
        animation: _controller,
        child: widget.child,
        builder: (context, child) => Transform.translate(
            offset: Offset(0, -6 * Curves.easeInOut.transform(_controller.value)), child: child),
      );
}

/// The teal tick that pops in, with rings rippling out.
class _DoneMark extends StatefulWidget {
  const _DoneMark();

  @override
  State<_DoneMark> createState() => _DoneMarkState();
}

class _DoneMarkState extends State<_DoneMark> with TickerProviderStateMixin {
  late final _pop = AnimationController(vsync: this, duration: const Duration(milliseconds: 650));
  late final _ripple = AnimationController(vsync: this, duration: const Duration(milliseconds: 2200));

  @override
  void didChangeDependencies() {
    super.didChangeDependencies();
    if (reduceMotion(context)) {
      _pop.value = 1;
    } else if (!_pop.isAnimating && _pop.value == 0) {
      _pop.forward();
      _ripple.repeat();
    }
  }

  @override
  void dispose() {
    _pop.dispose();
    _ripple.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    const size = 76.0;
    return SizedBox.square(
      dimension: size * 2,
      child: AnimatedBuilder(
        animation: Listenable.merge([_pop, _ripple]),
        builder: (context, _) {
          final pop = const Cubic(0.2, 0.8, 0.2, 1.2).transform(_pop.value);
          Widget ring(double phase) {
            final t = (_ripple.value + phase) % 1.0;
            return Transform.scale(
              scale: 1 + 0.95 * t,
              child: Container(
                width: size,
                height: size,
                decoration: BoxDecoration(
                  shape: BoxShape.circle,
                  border: Border.all(color: SkinColors.primary.withValues(alpha: 0.6 * (1 - t)), width: 2),
                ),
              ),
            );
          }

          return Stack(alignment: Alignment.center, children: [
            if (_ripple.isAnimating) ...[ring(0), ring(0.5)],
            Opacity(
              opacity: _pop.value.clamp(0.0, 1.0),
              child: Transform.scale(
                scale: 0.4 + 0.6 * pop,
                child: Container(
                  width: size,
                  height: size,
                  decoration: BoxDecoration(
                    color: SkinColors.primary,
                    shape: BoxShape.circle,
                    boxShadow: [
                      BoxShadow(color: SkinColors.primary.withValues(alpha: 0.12), spreadRadius: 10),
                      ...glow(SkinColors.primary, y: 20, blur: 40, spread: -16),
                    ],
                  ),
                  child: const Icon(Icons.check_rounded, color: Colors.white, size: 42, semanticLabel: 'Sent'),
                ),
              ),
            ),
          ]);
        },
      ),
    );
  }
}

/// The case reference, large, tap to copy.
class _ReferencePill extends StatelessWidget {
  const _ReferencePill({required this.caseId});

  final String caseId;

  @override
  Widget build(BuildContext context) {
    return Semantics(
      button: true,
      label: 'Your reference is $caseId. Tap to copy.',
      excludeSemantics: true,
      child: GestureDetector(
        onTap: () async {
          await Clipboard.setData(ClipboardData(text: caseId));
          if (context.mounted) toast(context, 'Reference copied');
        },
        child: Container(
          padding: const EdgeInsets.fromLTRB(18, 10, 14, 10),
          decoration: BoxDecoration(
            color: SkinColors.accentSoft,
            borderRadius: BorderRadius.circular(16),
            border: Border.all(color: SkinColors.primary.withValues(alpha: 0.2)),
          ),
          child: Row(mainAxisSize: MainAxisSize.min, children: [
            Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
              const Text('Your reference',
                  style: TextStyle(fontSize: 12, fontWeight: FontWeight.w600, color: SkinColors.muted)),
              Text(caseId,
                  key: const Key('reference'),
                  style: const TextStyle(
                    fontSize: 22,
                    fontWeight: FontWeight.w800,
                    letterSpacing: 0.8,
                    color: SkinColors.deep,
                    fontFeatures: [FontFeature.tabularFigures()],
                  )),
            ]),
            const SizedBox(width: 14),
            const Icon(Icons.copy_rounded, size: 18, color: SkinColors.deep),
          ]),
        ),
      ),
    );
  }
}
