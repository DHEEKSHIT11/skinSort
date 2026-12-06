"""Model decay: how well do the model's tiers match the dermatologists' final tiers lately?

Every review decision stores the model's tier next to the doctor's (src/queue/store.py decide()),
so the decisions are the ground truth. Cases scored by the fallback (model down) are left out.
    urgent recall    = cases the doctor called urgent that the model also flagged urgent
    urgent precision = cases the model flagged urgent that the doctor also called urgent
    override rate    = decisions where the doctor changed the tier
"""
from datetime import datetime
from typing import Any, Dict, List, Optional


def _ratio(hits: int, total: int) -> Optional[float]:
    return round(hits / total, 4) if total else None


def decay_report(decisions: List[Dict[str, Any]], scored_by: Dict[str, str], since: datetime,
                 cfg: Dict[str, Any]) -> Dict[str, Any]:
    """decisions = store.decisions(); scored_by = case_id -> "model" / "fallback"."""
    recent = [d for d in decisions
              if datetime.fromisoformat(d["decided_at"]) >= since and scored_by.get(d["case_id"], "model") == "model"]
    doctor_urgent = [d for d in recent if d["final_tier"] == "urgent"]
    model_urgent = [d for d in recent if d["model_tier"] == "urgent"]
    report = {
        "decisions": len(recent), "urgent_decisions": len(doctor_urgent),
        "urgent_recall": _ratio(sum(d["model_tier"] == "urgent" for d in doctor_urgent), len(doctor_urgent)),
        "urgent_precision": _ratio(sum(d["final_tier"] == "urgent" for d in model_urgent), len(model_urgent)),
        "override_rate": _ratio(sum(not d["agreed"] for d in recent), len(recent)),
    }
    reasons, warnings = [], []
    if len(recent) < cfg["min_decisions"]:
        report["status"] = "not enough data"
    else:
        if len(doctor_urgent) >= cfg["min_urgent_decisions"] and report["urgent_recall"] < cfg["min_urgent_recall"]:
            reasons.append(f"urgent recall {report['urgent_recall']:.2f} < {cfg['min_urgent_recall']:.2f} "
                           f"({len(doctor_urgent)} urgent decisions)")
        if report["override_rate"] > cfg["override_rate_warn"]:
            warnings.append(f"override rate {report['override_rate']:.2f} > {cfg['override_rate_warn']:.2f}")
        report["status"] = "decay" if reasons else "warning" if warnings else "ok"
    report["reasons"], report["warnings"] = reasons, warnings
    return report
