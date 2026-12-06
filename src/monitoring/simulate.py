"""Made-up cases for demonstrating drift detection and automatic retraining without patient data.

    python -m src.monitoring.check --simulate drift     # the real daily check, on simulated drifted cases
    python -m src.monitoring.simulate --project <id>    # a day of simulated history for the dashboard

Cases are drawn from the training reference (configs/monitoring_reference.json): with shift 0 they look
like the training photos; shift 1 darkens the photos by 60 brightness levels, pushes every answer to
"yes" and raises the urgent share (a simulated "drift" uses shift 0.5). Simulated decay = the model
misses urgent cases the doctor confirmed.
Everything simulated is labelled as such (report status, Slack text) and goes to separate Cloud
Monitoring metrics (custom.googleapis.com/skinsort/simulated/*), so it never mixes with live numbers
and never fires the live alerts.
"""
import argparse
import json
import random
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple

import yaml

from src.monitoring.features import ANSWERS
from src.queue.ranker import Case
from src.queue.store import CaseStore

KINDS = ("drift", "decay", "both")
SIM_PREFIX = "custom.googleapis.com/skinsort/simulated/"


def sample_value(ref: Dict[str, Any], rng: random.Random) -> float:
    """A number that lands in the reference's bins with the reference's shares."""
    edges = ref["edges"]
    i = rng.choices(range(len(edges) + 1), weights=ref["shares"])[0]
    low = edges[i - 1] if i > 0 else edges[0] - 10
    high = edges[i] if i < len(edges) else edges[-1] + 10
    return rng.uniform(low, high)


def sample_case(profile: Dict[str, Any], rng: random.Random, shift: float = 0.0) -> Tuple[Dict, Dict]:
    """(details, photo_stats) as the server stores them, like the training photos when shift = 0."""
    num, cat = profile["numeric"], profile["categorical"]

    def pick(name: str) -> str:
        shares = cat[name]["shares"]
        return rng.choices(list(shares), weights=list(shares.values()))[0]

    details = {}
    for q in ANSWERS:
        answer = "yes" if rng.random() < shift else pick(q)
        if answer != "unanswered":
            details[q] = answer
    sex = pick("sex")
    if sex != "unknown":
        details["sex"] = sex
    details["age"] = str(int(sample_value(num["age"], rng)))
    stats = {name: sample_value(num[name], rng) for name in ("brightness", "contrast", "sharpness")}
    stats["brightness"] -= 60 * shift
    return details, stats


def simulated_store(profile: Dict[str, Any], kind: str, now: datetime, cases: int = 200, decisions: int = 60,
                    seed: int = 7, shift: Optional[float] = None, decay: Optional[float] = None) -> CaseStore:
    """An in-memory queue with `cases` cases over the last week and `decisions` doctor decisions.
    kind "drift": shifted inputs, healthy model; "decay": normal inputs, the model misses urgent cases."""
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}")
    rng = random.Random(seed)
    shift = (0.5 if kind in ("drift", "both") else 0.0) if shift is None else shift
    decay = (1.0 if kind in ("decay", "both") else 0.0) if decay is None else decay
    urgent_share = (profile.get("urgent_share") or 0.52) + 0.3 * shift
    recall = 0.9 - 0.45 * decay                      # 0.90 healthy -> 0.45 decayed
    store = CaseStore()
    for i in range(cases):
        details, stats = sample_case(profile, rng, shift)
        sent = now - timedelta(hours=i * 168 / cases)
        if i < decisions:                            # reviewed: choose the doctor's tier, then the model's
            final = "urgent" if rng.random() < 0.35 else rng.choice(["priority", "routine"])
            if final == "urgent":
                tier = "urgent" if rng.random() < recall else "priority"
            else:
                tier = "urgent" if rng.random() < 0.4 else final     # the model flags generously
        else:
            tier = "urgent" if rng.random() < urgent_share else "priority"
        store.add_case(Case(f"sim{i:04d}", tier, 0.5, sent), "model", details, f"sim{i:04d}.jpg", photo_stats=stats)
        if i < decisions:
            store.decide(f"sim{i:04d}", final, now=sent + timedelta(minutes=30))
    return store


def history(project: str, profile: Dict[str, Any], cfg: Dict[str, Any], hours: int = 24,
            now: Optional[datetime] = None, session=None, pause: float = 0.0) -> List[Dict[str, Any]]:
    """Write `hours` + 1 hourly points of a simulated day (drift and decay growing from none to strong) to
    the simulated metrics, oldest first (Cloud Monitoring needs each series in time order)."""
    from src.monitoring import cloud_metrics
    from src.monitoring.check import evaluate, metric_values
    now = now or datetime.now(timezone.utc)
    written = []
    for i in range(hours, -1, -1):
        level = 1 - i / hours
        at = now - timedelta(hours=i)
        store = simulated_store(profile, "both", at, seed=i, shift=0.5 * level, decay=level)
        report = evaluate(store, profile, cfg, at)
        values = metric_values(report)
        cloud_metrics.write(project, values, at, session=session, prefix=SIM_PREFIX)
        written.append({"at": at.isoformat(), "status": report["status"], **values})
        if pause:
            time.sleep(pause)
    return written


def main(argv: Optional[List[str]] = None) -> None:
    from src.monitoring.check import CONFIG, REFERENCE
    parser = argparse.ArgumentParser(description="Write a day of simulated monitoring history to Cloud Monitoring")
    parser.add_argument("--history", type=int, default=24, help="hours of history, at most 24")
    parser.add_argument("--project", required=True)
    args = parser.parse_args(argv)
    cfg = yaml.safe_load(CONFIG.read_text())
    profile = json.loads(REFERENCE.read_text())
    for point in history(args.project, profile, cfg, min(args.history, 24)):
        print(f"{point['at'][:16]}  {point['status']:<8} max PSI {point['max_input_psi']}  "
              f"urgent recall {point['urgent_recall']}")
    print(f"simulated history written to {SIM_PREFIX}* in {args.project}")


if __name__ == "__main__":
    main()
