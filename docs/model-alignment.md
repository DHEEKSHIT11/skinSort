# SkinSort model alignment

The working implementation now follows the repository's data and model
contracts instead of treating the earlier handcrafted image baseline as the
production model.

## Data contract

`Data-Pipeline/dvc.yaml` is the source of truth. The model reads
`Data-Pipeline/data/processed/dataset.csv` and
`Data-Pipeline/data/processed/images/`, using the frozen `train`, `val`,
`test`, `pad_train`, `pad_val`, `pad_test`, and `fairness_test` splits from
`Data-Pipeline/dvc.lock`. Images are the pipeline's 384x384 centre-cropped,
Shades-of-Gray normalized JPEGs. Splits are group-aware and Fitzpatrick17k is
reserved for fairness evaluation.

## Model 1: severity

- `src/models/image_model.py` provides the repository's timm image classifier.
- `src/training/train.py` trains and selects image backbones by validation
  urgent AUC, with class weights `[1.0, 1.5, 3.0]`.
- `src/models/fusion_model.py` adds the six PAD-UFES answers plus six explicit
  missing indicators.
- `src/training/fit_final.py` fits the phone model out-of-fold, calibrates its
  probabilities, and chooses the urgent threshold without scoring rows with a
  backbone that trained on them.
- `src/training/bias.py` evaluates slices and fits only downward per-group
  thresholds for the deployed model.

## Model 2: queue ordering

`src/models/queue_model.py` and `src/queue/ranker.py` now use the repository's
transparent policy rather than a regressor trained on synthetic targets:

`base[tier] + urgent_weight * P(urgent) + aging_per_day * days_waiting`

The requested appointment-window feature is an additional operational term:
closing/overdue windows and narrow windows receive an explainable lift. Cases
with `P(urgent) >= urgent_threshold` receive the non-negotiable safety override;
future windows remain in the queue but are marked unavailable now.

Clinician-reviewed pairwise ordering labels are still needed before a learned
second-stage ranker should replace this policy. Until then, queue conformance
checks are plumbing tests, not clinical performance claims.

## Run order

```bash
# after DVC data and the required Python dependencies are available
python -m src.training.dataset
python -m src.training.train --backbone efficientnet_b3
python -m src.training.pipeline --fail-if-rejected
```

The final pipeline performs out-of-fold fusion, calibration, bias checks,
model selection, registry gating, export, and report collection.
