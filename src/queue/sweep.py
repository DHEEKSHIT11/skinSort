"""Try several aging settings in the clinic simulation, to pick one that meets the targets.

    python -m src.queue.sweep --aging 0.5 1 2 4 8 12
"""
import argparse
from dataclasses import replace

from src.queue.ranker import QueueConfig
from src.queue.simulate import make_arrivals, run_clinic, summarise


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare aging settings in the clinic simulation")
    parser.add_argument("--aging", type=float, nargs="+", default=[0.5, 1, 2, 4, 8, 12], help="aging_per_day values")
    parser.add_argument("--days", type=int, default=90)
    parser.add_argument("--per-day", type=float, default=10)
    parser.add_argument("--capacity", type=int, default=8)
    parser.add_argument("--cap-days", type=float, default=30, help="longest acceptable wait, in days")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    cases = make_arrivals(args.days, args.per_day, seed=args.seed)
    base = QueueConfig.load()
    fifo = summarise(run_clinic(cases, "fifo", args.capacity), args.cap_days)["urgent"]
    print(f"{len(cases)} patients, the doctor reviews {args.capacity} a day. First come, first served, "
          f"truly urgent patients: mean wait {fifo['mean']:.1f} days, median {fifo['median']:.1f}\n")
    print("aging/day | urgent mean  (speed-up) | urgent median  (speed-up) | urgent>cap  routine>cap | longest wait")
    for aging in args.aging:
        stats = summarise(run_clinic(cases, "queue", args.capacity, replace(base, aging_per_day=aging)), args.cap_days)
        urgent, routine = stats["urgent"], stats["routine"]
        longest = max(s["max"] for s in stats.values() if s is not None)
        print(f"{aging:>9g} | {urgent['mean']:>11.1f}  ({fifo['mean'] / urgent['mean']:>5.1f}x) | "
              f"{urgent['median']:>13.1f}  ({fifo['median'] / urgent['median']:>5.1f}x) | "
              f"{urgent['over_cap']:>10.0%}  {routine['over_cap']:>11.0%} | {longest:>12.1f}")


if __name__ == "__main__":
    main()
