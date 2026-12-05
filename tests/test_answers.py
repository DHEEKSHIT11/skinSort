"""Patient answers (src/serving/answers.py): 0-10 for itch and pain, yes / no for the rest."""
import math

import pytest
from fastapi import HTTPException

from src.serving.answers import canonical_answer, case_details, parse_answer


def test_itch_and_pain_take_0_to_10_and_the_model_sees_any_above_0_as_yes():
    assert canonical_answer("q_itch", "7") == "7" and parse_answer("7", "q_itch") == 1.0
    assert canonical_answer("q_hurt", " 10 ") == "10" and parse_answer("10", "q_hurt") == 1.0
    assert canonical_answer("q_itch", "0") == "0" and parse_answer("0", "q_itch") == 0.0
    assert canonical_answer("q_itch", "1") == "1" and parse_answer("1", "q_itch") == 1.0


def test_yes_no_still_work_everywhere_so_older_clients_keep_working():
    for name in ("q_itch", "q_grew", "q_hurt", "q_changed", "q_bleed", "q_elevation"):
        assert canonical_answer(name, "Yes") == "yes" and parse_answer("yes", name) == 1.0
        assert canonical_answer(name, "no") == "no" and parse_answer("no", name) == 0.0


def test_not_answered_is_none_for_storage_and_nan_for_the_model():
    assert canonical_answer("q_itch", "") is None and canonical_answer("q_bleed", None) is None
    assert math.isnan(parse_answer("", "q_itch")) and math.isnan(parse_answer(None, "q_grew"))


@pytest.mark.parametrize("name,value", [("q_itch", "11"), ("q_itch", "-1"), ("q_hurt", "7.5"),
                                        ("q_grew", "7"), ("q_bleed", "maybe"), ("q_itch", "lots")])
def test_anything_else_is_a_422(name, value):
    with pytest.raises(HTTPException) as caught:
        canonical_answer(name, value)
    assert caught.value.status_code == 422


def test_case_details_keep_only_given_answers_in_canonical_form():
    answers = {"q_itch": "8", "q_grew": "YES", "q_hurt": "", "q_bleed": "n"}
    assert case_details(answers, "F", " 61 ") == {"q_itch": "8", "q_grew": "yes", "q_bleed": "no",
                                                  "sex": "female", "age": "61"}
    with pytest.raises(HTTPException):
        case_details({}, "other", None)
