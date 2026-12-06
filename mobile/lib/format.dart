const _months = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];

String _two(int n) => n.toString().padLeft(2, '0');

/// "today, 10:02", "yesterday, 18:40" or "5 Dec 2026, 10:02", in the phone's time zone
/// (it follows "Sent" or "Reviewed").
String formatWhen(DateTime when, {DateTime? now}) {
  final t = when.toLocal();
  final today = (now ?? DateTime.now()).toLocal();
  final time = '${_two(t.hour)}:${_two(t.minute)}';
  final day = DateTime(t.year, t.month, t.day);
  final daysAgo = DateTime(today.year, today.month, today.day).difference(day).inDays;
  if (daysAgo == 0) return 'today, $time';
  if (daysAgo == 1) return 'yesterday, $time';
  return '${t.day} ${_months[t.month - 1]} ${t.year}, $time';
}
