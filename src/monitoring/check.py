"""Daily model check: data drift + model decay -> retrain or not.

    python -m src.monitoring.check                        # local SQLite queue (QUEUE_DB)
    CASE_STORE=firestore FIREBASE_PROJECT_ID=skinsort-512623 \
        python -m src.monitoring.check --cloud-metrics    # the live queue, numbers to Cloud Monitoring
    python -m src.monitoring.check --simulate drift       # demo: the same check on made-up drifted cases

Reads only the cases' answers, age, sex, photo measurements and the review decisions: no photos, no
names, no emails. Writes outputs/monitoring/report.json and report.md. In GitHub Actions it also sets
the step outputs `status` (ok / warning / retrain / not-enough-data), `reasons` and `simulated`, which
.github/workflows/model-monitoring.yml uses to start the training pipeline (model-pipeline-cd).
Exit code 0 in every case: a needed retrain is a result, not an error.
"""
import argparse
import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

from src.monitoring.decay import decay_report
from src.monitoring.drift import drift_report
from src.monitoring.features import case_features

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs" / "monitoring.yaml"
REFERENCE = ROOT / "configs" / "monitoring_reference.json"


def open_store():
    if os.environ.get("CASE_STORE", "").lower() == "firestore":
        from src.queue.firestore_store import FirestoreCaseStore
        return FirestoreCaseStore(project=os.environ.get("FIREBASE_PROJECT_ID"))
    from src.queue.store import CaseStore
    return CaseStore(os.environ.get("QUEUE_DB", "queue.db"))


def evaluate(store, profile: Dict[str, Any], cfg: Dict[str, Any], now: datetime,
             days: Optional[int] = None) -> Dict[str, Any]:
    since = now - timedelta(days=days or cfg["window_days"])
    cases = store.case_records_since(since)
    model_scored = [c for c in cases if c["scored_by"] == "model"]
    drift = drift_report(profile, [case_features(c) for c in cases], cfg,
                         urgent_flags=[c["tier"] == "urgent" for c in model_scored])
    scored_by = {c["case_id"]: c["scored_by"] for c in cases}
    decay = decay_report(store.decisions(), scored_by, since, cfg)

    reasons: List[str] = []
    if len(drift["drifted_inputs"]) >= cfg["drifted_inputs_to_retrain"]:
        reasons.append("data drift in " + ", ".join(
            f"{n} (PSI {drift['inputs'][n]['psi']:.2f})" for n in drift["drifted_inputs"]))
    if drift["prediction"]["status"] == "drift":
        p = drift["prediction"]
        reasons.append(f"prediction drift: {p['urgent_share']:.0%} of cases flagged urgent "
                       f"vs {p['reference_urgent_share']:.0%} on the validation photos")
    reasons += decay["reasons"]
    warnings = [f"{n} shifted a little (PSI {drift['inputs'][n]['psi']:.2f})" for n in drift["warning_inputs"]]
    warnings += [f"{n} drifted (PSI {drift['inputs'][n]['psi']:.2f}), below the {cfg['drifted_inputs_to_retrain']}"
                 f"-input rule" for n in drift["drifted_inputs"]] if not reasons else []
    warnings += decay["warnings"]
    if reasons:
        status = "retrain"
    elif not drift["enough_data"] and decay["status"] == "not enough data":
        status = "not-enough-data"
    else:
        status = "warning" if warnings else "ok"
    return {"checked_at": now.isoformat(), "window_days": days or cfg["window_days"], "since": since.isoformat(),
            "status": status, "reasons": reasons, "warnings": warnings, "drift": drift, "decay": decay,
            "reference": {"rows": profile["rows"], "source": profile.get("source"), "splits": profile.get("splits"),
                          "dataset_sha256": profile.get("dataset_sha256")}}


def metric_values(report: Dict[str, Any]) -> Dict[str, Optional[float]]:
    drift, decay = report["drift"], report["decay"]
    return {"cases_in_window": float(drift["cases"]), "drifted_inputs": float(len(drift["drifted_inputs"])),
            "max_input_psi": drift["max_psi"], "urgent_share_shift": drift["prediction"].get("shift"),
            "decisions_in_window": float(decay["decisions"]), "urgent_recall": decay["urgent_recall"],
            "urgent_precision": decay["urgent_precision"], "override_rate": decay["override_rate"],
            "retrain_needed": 1.0 if report["status"] == "retrain" else 0.0}


def mark_simulated(report: Dict[str, Any], kind: str) -> Dict[str, Any]:
    """Label a report made from simulated cases, so nobody mistakes it for the live queue."""
    report["simulated"] = kind
    report["reasons"] = [f"[simulated {kind}] {r}" for r in report["reasons"]]
    report["warnings"] = [f"[simulated {kind}] {w}" for w in report["warnings"]]
    return report


def render_markdown(report: Dict[str, Any]) -> str:
    drift, decay = report["drift"], report["decay"]
    sim = report.get("simulated")
    lines = [f"## Model monitoring: **{report['status']}**" + (f" (SIMULATED {sim}: made-up cases, no patient data)"
                                                               if sim else ""),
             f"Window: last {report['window_days']} days · {drift['cases']} cases · {decay['decisions']} decisions", ""]
    for title, items in (("Retrain because", report["reasons"]), ("Warnings", report["warnings"])):
        if items:
            lines += [f"**{title}:**"] + [f"- {x}" for x in items] + [""]
    lines += ["| Input | PSI | Status | Cases |", "|---|---|---|---|"]
    for name, item in drift["inputs"].items():
        lines.append(f"| {name} | {'-' if item['psi'] is None else item['psi']} | {item['status']} | {item['cases']} |")
    p = drift["prediction"]
    lines += ["", f"Prediction drift: {p['status']} (urgent share {p.get('urgent_share', '-')} vs reference "
                  f"{p['reference_urgent_share']})",
              f"Decay: {decay['status']} · urgent recall {decay['urgent_recall']} · urgent precision "
              f"{decay['urgent_precision']} · override rate {decay['override_rate']} "
              f"({decay['urgent_decisions']} urgent decisions)"]
    return "\n".join(lines) + "\n"


def github_outputs(report: Dict[str, Any]) -> None:
    out, summary = os.environ.get("GITHUB_OUTPUT"), os.environ.get("GITHUB_STEP_SUMMARY")
    if out:
        with open(out, "a") as f:
            f.write(f"status={report['status']}\n")
            f.write(f"simulated={report.get('simulated') or 'none'}\n")
            f.write(f"reasons={'; '.join(report['reasons'] or report['warnings'])}\n")
    if summary:
        with open(summary, "a") as f:
            f.write(render_markdown(report))


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Daily model check: data drift and model decay")
    parser.add_argument("--days", type=int, help="window in days (default: configs/monitoring.yaml)")
    parser.add_argument("--out", type=Path, default=Path("outputs/monitoring"))
    parser.add_argument("--cloud-metrics", action="store_true", help="also write the numbers to Cloud Monitoring")
    parser.add_argument("--simulate", choices=["drift", "decay", "both"],
                        help="demo: check made-up cases instead of the live queue (src/monitoring/simulate.py)")
    args = parser.parse_args(argv)
    cfg = yaml.safe_load(CONFIG.read_text())
    profile = json.loads(REFERENCE.read_text())
    now = datetime.now(timezone.utc)
    if args.simulate:
        from src.monitoring.simulate import simulated_store
        report = mark_simulated(evaluate(simulated_store(profile, args.simulate, now), profile, cfg, now, args.days),
                                args.simulate)
    else:
        report = evaluate(open_store(), profile, cfg, now, args.days)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "report.json").write_text(json.dumps(report, indent=1) + "\n")
    (args.out / "report.md").write_text(render_markdown(report))
    print(render_markdown(report))
    if args.cloud_metrics:
        from src.monitoring import cloud_metrics
        from src.monitoring.simulate import SIM_PREFIX
        project = os.environ.get("FIREBASE_PROJECT_ID") or os.environ.get("GOOGLE_CLOUD_PROJECT")
        prefix = SIM_PREFIX if args.simulate else cloud_metrics.PREFIX
        count = cloud_metrics.write(project, metric_values(report), now, prefix=prefix)
        print(f"cloud monitoring: wrote {count} metrics to {project} ({prefix}*)")
    github_outputs(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
