# Clinic simulation: does the review queue help?

Question: does ordering the dermatologist's list with the SkinSort queue get urgent cases seen sooner than plain
first come, first served, and does anyone get left behind?
Code: `src/queue/simulate.py` (the simulation) and `src/queue/sweep.py` (compares settings).
Tests: `tests/test_queue_simulate.py`.

## What was simulated

1. Patients arrive day by day (random, about 10 a day). Each has a TRUE tier (what a dermatologist would conclude)
   and the tier the MODEL gave.
2. One dermatologist reviews a fixed number of cases per day, until everyone has been reviewed.
3. The same patients go through two policies: first come, first served ("fifo"), and the real `rank()` function from
   `src/queue/ranker.py` with the settings in `configs/queue.yaml` ("queue").
4. We record how many days each patient waited, grouped by their true tier.

## What is real and what is assumed

Real: how often the model labels each true tier as routine / priority / urgent. These counts are the confusion matrix of
the phone model `fusion_oof_rw` on the 339-photo phone test set, from the development run with one global threshold
(`docs/figures/validation/`, threshold 0.076). The deployed model also uses per-group thresholds for sex and age group
(lowest for women) when the patient gives them; on this test set that catches 30 of the 35 urgent cases instead of 26 and labels
60% of cases urgent instead of 49%. The simulation shows the one-threshold behaviour.

Assumed (made up):
- Arrival rate and doctor capacity.
- The mix of true tiers (72 routine / 232 priority / 35 urgent, the same as that test set).
- P(urgent) is drawn from a range per tier chosen by the model. Inside a tier it carries no information about who is
  truly urgent. The real model's P(urgent) does carry some (AUC about 0.7), so the simulation understates the benefit.
- The doctor works every day of the week.

The phone test set is not typical: 34 of its 35 urgent cases are one cancer type, and the model labels about half of all
cases "urgent". Both limit what this simulation can show.

## Results

Truly urgent patients, days waiting. Speed-up = first come first served divided by the queue.

### Clinic A: overloaded (10 patients arrive a day, the doctor reviews 8), 90 days, 916 patients

First come, first served: urgent patients wait a mean of 14.2 days, median 12.8.

| aging per day | urgent mean (speed-up) | urgent median (speed-up) | urgent over 30 days | routine over 30 days | longest wait |
|---|---|---|---|---|---|
| 0.5 | 8.4 (1.7x) | 0.7 (17.5x) | 8% | 43% | 102.2 |
| 1 | 9.0 (1.6x) | 0.7 (17.5x) | 8% | 43% | 77.1 |
| 2 | 9.5 (1.5x) | 0.8 (16.6x) | 8% | 43% | 55.2 |
| 4 | 10.7 (1.3x) | 7.7 (1.7x) | 8% | 24% | 41.0 |
| 8 | 12.3 (1.2x) | 11.9 (1.1x) | 3% | 9% | 32.5 |
| 12 | 12.9 (1.1x) | 12.4 (1.0x) | 0% | 1% | 30.2 |

### Clinic B: balanced (10 patients arrive a day, the doctor reviews 10), 120 days, 1194 patients

First come, first served: urgent patients wait a mean of 1.7 days, median 1.6.

| aging per day | urgent mean (speed-up) | urgent median (speed-up) | urgent over 30 days | routine over 30 days | longest wait |
|---|---|---|---|---|---|
| 0.5 | 1.3 (1.3x) | 0.7 (2.4x) | 0% | 0% | 19.5 |
| 1 | 1.2 (1.3x) | 0.7 (2.4x) | 0% | 0% | 19.0 |
| 2 | 1.3 (1.3x) | 0.7 (2.4x) | 0% | 0% | 19.0 |
| 4 | 1.3 (1.3x) | 0.7 (2.3x) | 0% | 0% | 15.5 |
| 8 | 1.3 (1.3x) | 0.7 (2.3x) | 0% | 0% | 10.5 |
| 12 | 1.3 (1.3x) | 0.7 (2.3x) | 0% | 0% | 8.4 |

## What this shows

- When the clinic keeps up with demand (B), the queue meets both project targets on the median: the median urgent
  patient is seen 2.3 to 2.4 times sooner (the mean only 1.3 times, see below), and nobody waits over 30 days. Stronger aging costs nothing there and shortens the longest
  wait from 19.5 to 8.4 days.
- When demand permanently exceeds capacity (A), no setting meets both targets. A queue reorders a line; it cannot add
  doctor time. Weak aging serves urgent-looking cases fast but leaves 43% of routine patients waiting over 30 days.
  Strong aging protects everyone but removes the benefit.
- The mean speed-up for urgent patients stays below 2x in both clinics (1.1x to 1.7x). About 3 in 10 truly urgent
  patients get a lower tier from the model, and they wait like everyone else. This is a model limit, not a queue setting.

## Chosen setting

`aging_per_day: 12` in `configs/queue.yaml`. It keeps the promise that nobody is forgotten, and in a clinic that keeps up
it gives up nothing. The cost appears only in an overloaded clinic, where it behaves almost like first come, first served.
A lower value such as 4 keeps some prioritisation under overload (median 1.7x faster) but leaves 24% of routine
patients waiting over 30 days.

## Limits

- One random seed (42) and one made-up arrival pattern per clinic. Results will vary with other seeds and loads.
- The model's behaviour comes from a small, unrepresentative test set (35 urgent cases).
- Not simulated: weekends, clinicians' different speeds, patients who resubmit, cases the doctor re-ranks.

## Reproduce

    python -m src.queue.simulate
    python -m src.queue.sweep
    python -m src.queue.sweep --capacity 10 --days 120
