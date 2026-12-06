"""Data drift: are recent cases still like the photos and answers the model was trained on?

Each input is compared with the Population Stability Index (PSI) on the reference's bins:
numbers in ten bins cut at the training deciles, categories by their shares.
    PSI < 0.10 stable · 0.10-0.25 some shift (warning) · > 0.25 large shift (drift)
Prediction drift: the share of model-scored cases flagged urgent vs the share on the validation photos.
"""
from typing import Any, Dict, Iterable, List, Optional

import numpy as np

from src.monitoring.features import CATEGORICAL, NUMERIC

EPS = 1e-4          # an empty bin would make PSI infinite


def psi(expected: Iterable[float], actual: Iterable[float]) -> float:
    e = np.clip(np.asarray(list(expected), dtype=float), EPS, None)
    a = np.clip(np.asarray(list(actual), dtype=float), EPS, None)
    return float(np.sum((a - e) * np.log(a / e)))


def bin_shares(values: List[float], edges: List[float]) -> List[float]:
    counts = np.bincount(np.searchsorted(edges, values, side="right"), minlength=len(edges) + 1)
    return (counts / max(len(values), 1)).tolist()


def build_profile(rows: List[Dict[str, Any]], bins: int = 10) -> Dict[str, Any]:
    """The reference: bin edges and shares for each number, shares for each category."""
    numeric = {}
    for name in NUMERIC:
        values = [r[name] for r in rows if r.get(name) is not None]
        edges = sorted(set(np.quantile(values, np.linspace(0, 1, bins + 1)[1:-1]).round(4).tolist()))
        numeric[name] = {"edges": edges, "shares": bin_shares(values, edges), "n": len(values)}
    categorical = {}
    for name in CATEGORICAL:
        values = [r[name] for r in rows]
        cats = sorted(set(values))
        categorical[name] = {"shares": {c: values.count(c) / len(values) for c in cats}, "n": len(values)}
    return {"rows": len(rows), "numeric": numeric, "categorical": categorical}


def status_of(value: Optional[float], warn: float, drift: float) -> str:
    if value is None:
        return "not enough data"
    return "drift" if value > drift else "warning" if value > warn else "ok"


def drift_report(profile: Dict[str, Any], live: List[Dict[str, Any]], cfg: Dict[str, Any],
                 urgent_flags: Optional[List[bool]] = None) -> Dict[str, Any]:
    """live = case_features() of the recent cases; urgent_flags = model tier == urgent for model-scored cases."""
    inputs: Dict[str, Dict[str, Any]] = {}
    for name, ref in profile["numeric"].items():
        values = [r[name] for r in live if r.get(name) is not None]
        value = psi(ref["shares"], bin_shares(values, ref["edges"])) if len(values) >= cfg["min_cases"] else None
        inputs[name] = {"psi": value, "cases": len(values)}
    for name, ref in profile["categorical"].items():
        values = [r[name] for r in live]
        cats = sorted(set(ref["shares"]) | set(values))
        live_shares = [values.count(c) / len(values) for c in cats] if values else []
        value = psi([ref["shares"].get(c, 0.0) for c in cats], live_shares) if len(values) >= cfg["min_cases"] else None
        inputs[name] = {"psi": value, "cases": len(values)}
    for item in inputs.values():
        item["status"] = status_of(item["psi"], cfg["psi_warn"], cfg["psi_drift"])
        item["psi"] = None if item["psi"] is None else round(item["psi"], 4)

    prediction: Dict[str, Any] = {"reference_urgent_share": profile.get("urgent_share"), "cases": len(urgent_flags or [])}
    if urgent_flags and len(urgent_flags) >= cfg["min_cases"] and profile.get("urgent_share") is not None:
        share = sum(urgent_flags) / len(urgent_flags)
        shift = share - profile["urgent_share"]
        prediction.update(urgent_share=round(share, 4), shift=round(shift, 4),
                          status="drift" if abs(shift) > cfg["urgent_share_shift_to_retrain"] else "ok")
    else:
        prediction["status"] = "not enough data"

    drifted = sorted(n for n, i in inputs.items() if i["status"] == "drift")
    judged = [i["psi"] for i in inputs.values() if i["psi"] is not None]
    return {"cases": len(live), "inputs": inputs, "drifted_inputs": drifted,
            "warning_inputs": sorted(n for n, i in inputs.items() if i["status"] == "warning"),
            "max_psi": max(judged) if judged else None, "prediction": prediction,
            "enough_data": len(live) >= cfg["min_cases"]}
