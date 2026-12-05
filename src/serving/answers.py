"""The patient's answers: checking them, storing them, and turning them into model inputs.

Six questions come from PAD-UFES-20, where each was recorded as yes / no. Itch and pain are
asked on the standard 0-10 rating scale instead (0 = none, 10 = worst). The model only knows
yes / no, so for the model 0 means no and 1-10 means yes; the dermatologist sees the number.
"""
from typing import Dict, Optional

import numpy as np
from fastapi import HTTPException

ANSWERS = ["q_itch", "q_grew", "q_hurt", "q_changed", "q_bleed", "q_elevation"]
SCALED = {"q_itch", "q_hurt"}                      # 0-10 rating; the rest are yes / no
YES, NO = {"yes", "y", "1", "true"}, {"no", "n", "0", "false"}
SEXES = {"female": "female", "f": "female", "male": "male", "m": "male"}


def _blank(value: Optional[str]) -> bool:
    return value is None or value.strip() == ""


def canonical_answer(name: str, value: Optional[str]) -> Optional[str]:
    """The answer as stored and shown to the doctor: "yes", "no", "0".."10" (itch, pain) or None.

    yes / no are accepted for every question, so older clients keep working; 0-10 only for
    itch and pain. Anything else is a 422 the patient can fix.
    """
    if _blank(value):
        return None
    v = value.strip().lower()
    if name in SCALED and v.isdigit() and 0 <= int(v) <= 10:
        return str(int(v))
    if v in YES:
        return "yes"
    if v in NO:
        return "no"
    allowed = "0-10, yes or no" if name in SCALED else "yes or no"
    raise HTTPException(422, f"{name} must be {allowed}, or empty for not sure; got {value!r}")


def parse_answer(value: Optional[str], name: str = "") -> float:
    """Model input: 1.0 (yes, or any itch / pain above 0), 0.0 (no, or 0) or NaN (not answered)."""
    answer = canonical_answer(name, value)
    if answer is None:
        return np.nan
    if answer in ("yes", "no"):
        return 1.0 if answer == "yes" else 0.0
    return 1.0 if int(answer) > 0 else 0.0


def parse_sex(value: Optional[str]) -> Optional[str]:
    if _blank(value):
        return None
    v = value.strip().lower()
    if v in SEXES:
        return SEXES[v]
    raise HTTPException(422, f"sex must be female/male or empty, got {value!r}")


def parse_age(value: Optional[str]) -> Optional[float]:
    if _blank(value):
        return None
    try:
        age = float(value)
    except ValueError:
        age = -1.0
    if not 0 <= age <= 120:
        raise HTTPException(422, f"age must be a number of years (0-120) or empty, got {value!r}")
    return age


def case_details(answers: Dict[str, Optional[str]], sex: Optional[str], age: Optional[str]) -> Dict[str, str]:
    """What is stored with a case: checked answers in their canonical form, sex and age.

    Raises a 422 before anything is saved, even when the model is down and nothing scores the case.
    """
    details = {name: canonical_answer(name, answers.get(name)) for name in ANSWERS}
    if parse_sex(sex) is not None:
        details["sex"] = parse_sex(sex)
    if parse_age(age) is not None:
        details["age"] = age.strip()
    return {k: v for k, v in details.items() if v is not None}
