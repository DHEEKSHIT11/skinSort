# SkinSort model pipeline

This module implements the two-stage SkinSort model pipeline. Model 1 reads a
dermatology image and produces probabilities for `routine`, `priority`, and
`urgent`. Model 2 combines those probabilities with wait time, appointment
window constraints, availability, and clinician overrides.

The baseline is intentionally transparent while the project collects
clinician-approved ranking examples. It can later be replaced by a learned
ranking model without changing the input/output contract.

## Ranking behavior

- Severity is represented by all three probabilities, not only the argmax label.
- Waiting time grows logarithmically, so old cases gain priority without
  dominating the queue immediately.
- A closing or overdue latest appointment time adds a separate deadline signal.
- Narrow appointment windows add a modest scheduling signal, while future
  windows remain ineligible until their earliest time.
- Cases above `urgent_threshold` receive a safety override and stay ahead of
  non-overridden cases.
- Future availability windows are marked `not_available` and placed after cases
  that can be scheduled now.
- Clinician overrides are explicit and included in the result for auditability.

```python
from datetime import datetime, timezone

from src.queue.ranker import AppointmentRequest, QueueRanker, SeverityPrediction

request = AppointmentRequest(
    case_id="case-001",
    submitted_at=datetime.now(timezone.utc),
    severity=SeverityPrediction(routine=0.05, priority=0.15, urgent=0.80),
)

result = QueueRanker().rank(request)
print(result.severity_tier, result.score, result.safety_override)
```

The next step for a learned second-stage model is to collect cases with the
severity output, wait-time context, availability constraints, and the final
clinician-approved ordering. Those records can be used to train and evaluate a
learning-to-rank model while retaining the safety checks around it.

## Training and model selection

The reproducible training entry point is:

```bash
python3 -m scripts.train_baselines /path/to/train_manifest.jsonl \
  --eval-manifest /path/to/test_manifest.jsonl \
  --fairness-manifest /path/to/fairness_test_manifest.jsonl \
  --output reports/pipeline_metrics.json \
  --tracking-file reports/experiment_runs.jsonl \
  --model-output artifacts/severity_model.joblib
```

The pipeline loads manifests generated from the repository's frozen DVC
processed-image outputs. Model 1 uses a deterministic CPU-only extractor with
RGB/HSV, texture, spatial contrast, and gradient features. It evaluates a
documented candidate set using three-fold stratified cross-validation. The
selection score combines balanced accuracy, macro-F1, urgent recall, and a
fairness-slice disparity penalty. The final model is then evaluated once on the
untouched test manifest.

The current Model 2 evaluation uses a transparent prototype scheduling policy
because clinician-approved queue-order labels do not yet exist. It is not
presented as clinical truth. Collecting clinician-approved pairwise queue
decisions is the next step before replacing the policy target with a learned
ranking target.

The severity baseline uses a higher urgent-class training weight because missed
urgent cases are more costly than a routine/priority misclassification. This is
a safety-oriented operating point, not a claim that the resulting model is
clinically validated.

The saved Model 1 artifact exposes `predict_proba` for the three severity
classes and can be reloaded with `joblib.load`. Model 2 consumes those
probabilities rather than a hard severity label. The urgent safety override is
still applied after the queue score.

## Validation, bias, and sensitivity

The report includes:

- holdout accuracy, balanced accuracy, macro-F1, log loss, confusion matrix,
  per-class recall, and urgent recall;
- source slices on the test split and Fitzpatrick slices on the separate
  fairness split;
- candidate-model CV results and the selected hyperparameters;
- permutation-importance sensitivity analysis on the untouched holdout;
- SVG model-selection, confusion-matrix, and fairness-slice visuals.

Candidate selection applies a modest fairness penalty but does not use
protected attributes as image features. Small Fitzpatrick slices are reported
with their sample counts and should not be interpreted as stable estimates.
The release gate blocks weak holdout, urgent-recall, queue, or fairness results.
The rollback guard compares a candidate report with a previous release and
blocks deployment when a monitored metric drops by more than two percentage
points.

Run the release gate and visuals with:

```bash
python3 -m scripts.validate_release reports/pipeline_metrics.json
python3 -m scripts.render_report_assets reports/pipeline_metrics.json
python3 -m scripts.compare_releases reports/previous_metrics.json reports/pipeline_metrics.json
```

For the repository's DVC data, prepare fixed manifests first:

```bash
python3 -m scripts.prepare_dvc_manifests \
  --dataset-csv Data-Pipeline/data/processed/dataset.csv \
  --images-dir Data-Pipeline/data/processed/images \
  --output-dir manifests

python3 -m scripts.train_baselines manifests/train_manifest.jsonl \
  --eval-manifest manifests/test_manifest.jsonl \
  --fairness-manifest manifests/fairness_test_manifest.jsonl \
  --output reports/pipeline_metrics.json \
  --tracking-file reports/experiment_runs.jsonl \
  --model-output artifacts/severity_model.joblib
```

## Reproducibility and deployment

`Dockerfile` packages the training entry point. `.github/workflows/model-pipeline.yml`
pulls DVC data after GCP workload-identity authentication, trains the model,
runs the release gates, renders audit assets, and uploads the report and model
artifact as a workflow artifact. Configure the
`GCP_WORKLOAD_IDENTITY_PROVIDER` and `GCP_SERVICE_ACCOUNT` repository secrets
before enabling it.

Registry publication is deliberately opt-in:

```bash
pip install -r requirements-registry.txt
python3 -m scripts.publish_model \
  --model artifacts/severity_model.joblib \
  --report reports/pipeline_metrics.json \
  --registry-uri gs://your-model-registry/skinsort \
  --version v3
```

This command only uploads when explicitly invoked with authenticated GCP
credentials. The pipeline itself never publishes a model automatically.
