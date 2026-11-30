"""Clinic simulation: does the queue get urgent cases seen sooner than first come, first served?

1. make_arrivals: a made-up stream of patients. Each has a TRUE tier (what a dermatologist would conclude)
   and the tier the MODEL gave it, copied from the team's real phone-photo test.
2. run_clinic: a doctor who can review a fixed number of cases a day, using one of two policies:
   "fifo" (oldest first) or "queue" (our ranker, with the real settings from configs/queue.yaml).
3. summarise / main: how long each kind of patient waited under each policy.

    python -m src.queue.simulate --days 90 --per-day 10 --capacity 8
"""
import argparse
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

import numpy as np

from src.queue.ranker import TIERS, Case, QueueConfig, rank

START = datetime(2026, 1, 1, tzinfo=timezone.utc)
POLICIES = ("fifo", "queue")

# From the pad_test confusion matrix in docs/figures (model fusion_oof_rw, threshold 0.076).
# Each row is a true tier; the numbers are how often the model said (routine, priority, urgent).
MODEL_GIVEN_TRUE = {
    "routine": (34, 8, 30),
    "priority": (5, 118, 109),
    "urgent": (2, 7, 26),
}
# How common each true tier is in that same test set (72 / 232 / 35 photos).
TRUE_MIX = {"routine": 72, "priority": 232, "urgent": 35}

# P(urgent) the model gives, by the tier it chose (assumed ranges; 0.076 is the real urgent threshold).
P_URGENT_RANGE = {"routine": (0.0, 0.03), "priority": (0.03, 0.076), "urgent": (0.076, 0.5)}


@dataclass(frozen=True)
class SimCase:
    case_id: str
    true_tier: str
    model_tier: str
    p_urgent: float
    arrived_at: datetime


def _weights(counts) -> np.ndarray:
    values = np.asarray(counts, dtype=float)
    return values / values.sum()


def make_arrivals(days: int, per_day: float, true_mix: Optional[Dict[str, float]] = None,
                  seed: int = 42) -> List[SimCase]:
    """Patients arrive at about per_day a day (random, Poisson), oldest first."""
    rng = np.random.default_rng(seed)
    mix = _weights([(true_mix or TRUE_MIX)[t] for t in TIERS])
    cases = []
    for day in range(days):
        for _ in range(int(rng.poisson(per_day))):
            true_tier = str(rng.choice(TIERS, p=mix))
            model_tier = str(rng.choice(TIERS, p=_weights(MODEL_GIVEN_TRUE[true_tier])))
            low, high = P_URGENT_RANGE[model_tier]
            cases.append((day + float(rng.uniform()), true_tier, model_tier, float(rng.uniform(low, high))))
    cases.sort()
    return [SimCase(f"s{i:04d}", true_tier, model_tier, p, START + timedelta(days=when))
            for i, (when, true_tier, model_tier, p) in enumerate(cases, start=1)]


def run_clinic(cases: List[SimCase], policy: str, capacity: int,
               config: Optional[QueueConfig] = None) -> List[Dict[str, Any]]:
    """Each day the doctor reviews up to `capacity` waiting cases. Runs until everyone has been reviewed.

    Returns one record per case with how many days it waited."""
    if policy not in POLICIES:
        raise ValueError(f"policy must be one of {POLICIES}, got {policy!r}")
    config = config or QueueConfig.load()
    arriving = list(cases)               # oldest first
    waiting: List[SimCase] = []          # stays oldest first
    done: List[Dict[str, Any]] = []
    day = 0
    while arriving or waiting:
        day += 1
        now = START + timedelta(days=day)
        while arriving and arriving[0].arrived_at <= now:
            waiting.append(arriving.pop(0))
        if policy == "fifo":
            chosen = waiting[:capacity]
        else:
            by_id = {c.case_id: c for c in waiting}
            ranked = rank([Case(c.case_id, c.model_tier, c.p_urgent, c.arrived_at) for c in waiting], config, now)
            chosen = [by_id[r.case_id] for r in ranked[:capacity]]
        chosen_ids = {c.case_id for c in chosen}
        for c in chosen:
            done.append({"case_id": c.case_id, "true_tier": c.true_tier, "model_tier": c.model_tier,
                         "wait_days": (now - c.arrived_at).total_seconds() / 86400})
        waiting = [c for c in waiting if c.case_id not in chosen_ids]
    return done


def summarise(results: List[Dict[str, Any]], cap_days: float = 30.0) -> Dict[str, Optional[Dict[str, Any]]]:
    """Wait statistics (in days) for each true tier."""
    out: Dict[str, Optional[Dict[str, Any]]] = {}
    for tier in TIERS:
        waits = np.array([r["wait_days"] for r in results if r["true_tier"] == tier])
        out[tier] = None if waits.size == 0 else {
            "cases": int(waits.size), "mean": float(waits.mean()), "median": float(np.median(waits)),
            "p95": float(np.percentile(waits, 95)), "max": float(waits.max()),
            "over_cap": float((waits > cap_days).mean())}
    return out


def _line(s: Dict[str, Any]) -> str:
    return f"mean {s['mean']:5.1f}  median {s['median']:5.1f}  p95 {s['p95']:5.1f}  max {s['max']:5.1f}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Clinic simulation: first come, first served vs the SkinSort queue")
    parser.add_argument("--days", type=int, default=90, help="days during which patients arrive")
    parser.add_argument("--per-day", type=float, default=10, help="average new patients a day")
    parser.add_argument("--capacity", type=int, default=8, help="cases the doctor reviews a day")
    parser.add_argument("--cap-days", type=float, default=30, help="longest acceptable wait, in days")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    cases = make_arrivals(args.days, args.per_day, seed=args.seed)
    results = {p: summarise(run_clinic(cases, p, args.capacity), args.cap_days) for p in POLICIES}
    print(f"{len(cases)} patients over {args.days} days; the doctor reviews {args.capacity} a day")
    print("Days each patient waited for review, grouped by their TRUE tier:\n")
    for tier in reversed(TIERS):
        fifo, queue = results["fifo"][tier], results["queue"][tier]
        if fifo is not None and queue is not None:
            print(f"{tier} ({fifo['cases']} patients)")
            print(f"   first come, first served: {_line(fifo)}")
            print(f"   SkinSort queue:           {_line(queue)}\n")
    urgent_fifo, urgent_queue = results["fifo"]["urgent"], results["queue"]["urgent"]
    if urgent_fifo is not None and urgent_queue is not None:
        print(f"Truly urgent patients: mean wait {urgent_fifo['mean'] / urgent_queue['mean']:.1f}x shorter, "
              f"median {urgent_fifo['median'] / urgent_queue['median']:.1f}x shorter with the queue")
    for tier in reversed(TIERS):
        fifo, queue = results["fifo"][tier], results["queue"][tier]
        if fifo is not None and queue is not None:
            print(f"{tier} patients waiting more than {args.cap_days:g} days: "
                  f"{fifo['over_cap']:.0%} first come first served, {queue['over_cap']:.0%} with the queue")


if __name__ == "__main__":
    main()
