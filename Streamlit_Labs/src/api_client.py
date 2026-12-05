import math


FEATURE_NAMES = (
    "sepal_length",
    "sepal_width",
    "petal_length",
    "petal_width",
)


def normalize_prediction_input(payload):
    """Accept the lab's wrapped JSON format or a direct feature object."""
    if not isinstance(payload, dict):
        return None, "The JSON file must contain an object."

    if "input_test" in payload:
        payload = payload["input_test"]
    if not isinstance(payload, dict):
        return None, "The 'input_test' value must be an object."

    missing = [name for name in FEATURE_NAMES if name not in payload]
    if missing:
        return None, "Missing required measurements: " + ", ".join(missing)

    normalized = {}
    for name in FEATURE_NAMES:
        value = payload[name]
        if isinstance(value, bool):
            return None, f"'{name}' must be a number between 0 and 10."
        try:
            number = float(value)
        except (TypeError, ValueError):
            return None, f"'{name}' must be a number between 0 and 10."
        if not math.isfinite(number) or number <= 0 or number > 10:
            return None, f"'{name}' must be a finite number greater than 0 and at most 10."
        normalized[name] = number

    return normalized, None
