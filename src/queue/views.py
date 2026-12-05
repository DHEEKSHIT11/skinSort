"""Other ways for a dermatologist to look at the open queue: sorted differently, or one age group only.

The recommended order (src/queue/ranker.py: urgency tier, P(urgent), and waiting time so nobody is
forgotten) stays the default and keeps each case's queue number; these views only re-arrange or
narrow what is shown.

    recommended  the queue order
    severity     the model's tier (urgent first), then P(urgent), then the longest waiting
    oldest       earliest photo first
    pain, itch   highest 0-10 rating first; "yes" (some, intensity unknown) next; then 0 / "no"; then not answered
"""
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

SORTS = ("recommended", "severity", "oldest", "pain", "itch")
# the data pipeline's age bins (Data-Pipeline/params.yaml: 0, 30, 45, 60, 75, 120), also used for the fairness checks
AGE_GROUPS: Dict[str, Optional[Tuple[float, float]]] = {
    "0-29": (0, 30), "30-44": (30, 45), "45-59": (45, 60), "60-74": (60, 75), "75+": (75, 121), "unknown": None}
TIER_RANK = {"urgent": 0, "priority": 1, "routine": 2}
SCALE_FIELD = {"pain": "q_hurt", "itch": "q_itch"}


def age_group(details: Dict[str, Any]) -> str:
    """The case's age group, or "unknown" when no age was given."""
    try:
        age = float(details.get("age"))
    except (TypeError, ValueError):
        return "unknown"
    for name, bounds in AGE_GROUPS.items():
        if bounds is not None and bounds[0] <= age < bounds[1]:
            return name
    return "unknown"


def answer_rank(value: Any) -> Tuple[int, int]:
    """Sort key for an itch / pain answer, most first."""
    v = str(value or "").strip().lower()
    if v.isdigit():
        return (0, -int(v)) if int(v) > 0 else (2, 0)
    return {"yes": (1, 0), "no": (2, 0)}.get(v, (3, 0))


def arrange(ranked: List[Dict[str, Any]], sort: str = "recommended", age: str = "all") -> List[Dict[str, Any]]:
    """ranked: open case records in the recommended order. Returns the ones to show, in the chosen order.

    Sorting is stable, so cases that tie keep their recommended order.
    """
    if sort not in SORTS:
        raise ValueError(f"sort must be one of {SORTS}, got {sort!r}")
    if age != "all" and age not in AGE_GROUPS:
        raise ValueError(f"age must be 'all' or one of {tuple(AGE_GROUPS)}, got {age!r}")
    shown = [r for r in ranked if age == "all" or age_group(r["details"]) == age]
    if sort == "severity":
        shown.sort(key=lambda r: (TIER_RANK.get(r["tier"], 3), -r["p_urgent"], datetime.fromisoformat(r["submitted_at"])))
    elif sort == "oldest":
        shown.sort(key=lambda r: (datetime.fromisoformat(r["submitted_at"]), r["case_id"]))
    elif sort in SCALE_FIELD:
        shown.sort(key=lambda r: answer_rank(r["details"].get(SCALE_FIELD[sort])))
    return shown
