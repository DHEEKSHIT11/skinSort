"""The inputs that drift monitoring compares, read the same way from a training row and a live case.

Training rows (Data-Pipeline dataset.csv) store answers as 1 / 0 / blank; live cases store "yes" /
"no" or 0-10 for itch and pain (src/serving/answers.py). Both become "yes" / "no" / "unanswered".
Photo measurements come from the same function on both sides (src/intake/quality.py measure()).
"""
import math
from typing import Any, Dict, Optional

ANSWERS = ["q_itch", "q_grew", "q_hurt", "q_changed", "q_bleed", "q_elevation"]
NUMERIC = ["brightness", "contrast", "sharpness", "age"]
CATEGORICAL = ["sex", *ANSWERS]


def _missing(value: Any) -> bool:
    return value is None or (isinstance(value, float) and math.isnan(value)) or str(value).strip() == ""


def answer_state(value: Any) -> str:
    if _missing(value):
        return "unanswered"
    text = str(value).strip().lower()
    if text in ("yes", "true"):
        return "yes"
    if text in ("no", "false"):
        return "no"
    try:
        return "yes" if float(text) > 0 else "no"         # 0-10 scale, or 1.0 / 0.0 in the training data
    except ValueError:
        return "unanswered"


def sex_state(value: Any) -> str:
    text = "" if _missing(value) else str(value).strip().lower()
    return text if text in ("female", "male") else "unknown"


def number(value: Any) -> Optional[float]:
    if _missing(value):
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(out) else out


def training_features(row: Dict[str, Any]) -> Dict[str, Any]:
    """One row of dataset.csv."""
    out: Dict[str, Any] = {name: number(row.get(name)) for name in NUMERIC}
    out["sex"] = sex_state(row.get("sex"))
    out.update({q: answer_state(row.get(q)) for q in ANSWERS})
    return out


def case_features(record: Dict[str, Any]) -> Dict[str, Any]:
    """One stored case (CaseStore / FirestoreCaseStore record)."""
    details, stats = record.get("details") or {}, record.get("photo_stats") or {}
    out: Dict[str, Any] = {name: number(stats.get(name)) for name in ("brightness", "contrast", "sharpness")}
    out["age"] = number(details.get("age"))
    out["sex"] = sex_state(details.get("sex"))
    out.update({q: answer_state(details.get(q)) for q in ANSWERS})
    return out
