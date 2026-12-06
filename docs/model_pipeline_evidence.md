# Model pipeline: evidence that it runs

What the CI/CD pipeline produced on GitHub and Google Cloud (assignment §2.6, §7, §8.7). The code and the
reasoning are in [model_pipeline_report.md](model_pipeline_report.md); charts in [figures/](figures/README.md).

## Deployment, monitoring and automatic retraining (December 2026)

The live service is Cloud Run `skinsort` (us-central1), behind https://skinsortapp.web.app. How it
is set up and deployed: [deployment.md](deployment.md).

### Deploys by the pipeline (job `deploy`, `deploy/deploy.sh`)

Each deploy follows the same steps: a revision with no traffic, the smoke test (`src/serving/smoke.py`:
the model loads and scores a photo, pages, sign-in rules), the switch, then a check of the public
address with rollback on failure.

| Run started (UTC) | Trigger | Commit | Run | Result |
|---|---|---|---|---|
| 2026-12-05 23:56 | CI passed after the merge of PR #26 | `f6f662e` | [47585097280](https://github.com/DHEEKSHIT11/skinSort/actions/runs/47585097280) | success: `v22`, deploy approved by the reviewer, revision `skinsort-00002-paj` |
| 2026-12-06 01:08 | CI passed after the merge of PR #27 | `8a5318c` | [47591494411](https://github.com/DHEEKSHIT11/skinSort/actions/runs/47591494411) | success: `v23`, the first deploy through `deploy/deploy.sh`, revision `skinsort-00004-noz`; the deploy job waited for approval until 17:54 and went live at 17:56 |
| 2026-12-06 19:41 | **started by the monitoring workflow** (simulated drift, below) | `f2877ca` | [47693015888](https://github.com/DHEEKSHIT11/skinSort/actions/runs/47693015888) | success: retrained, gates passed, `v24` deployed **automatically, no approval**, revision `skinsort-00006-hel` |
| 2026-12-06 21:41 | CI passed after the merge of PR #29 | `9f8d17d` | [47705442222](https://github.com/DHEEKSHIT11/skinSort/actions/runs/47705442222) | success: `v25`, no approval, revision `skinsort-00008-cef` |
| 2026-12-06 21:52 | CI passed after the merge of PR #30 | `8e323dc` | [47706542503](https://github.com/DHEEKSHIT11/skinSort/actions/runs/47706542503) | success: `v26`, no approval, revision `skinsort-00010-muj` |
| 2026-12-06 22:16 | CI passed after the merge of PR #32 | `8bed8dc` | [47709100134](https://github.com/DHEEKSHIT11/skinSort/actions/runs/47709100134) | success: `v27`, no approval, revision `skinsort-00012-ger` |

v27 is live at the time of writing (2026-12-06); the current version is in
`gs://skinsort-data-asdr/models/skinsort-triage/latest.json`. Merges that change only docs or `mobile/` run no CI and
so no CD: the merges of PR #28 (`f2877ca`) and PR #31 (`a782e39`) started no CD run (v24 ran on `f2877ca` only
because the monitoring workflow started it).

### Automatic retraining, end to end (2026-12-06)

1. [Monitoring run 47692976431](https://github.com/DHEEKSHIT11/skinSort/actions/runs/47692976431) was started by hand with `simulate = drift`, i.e. made-up
   cases sampled from the training photos and then shifted (`src/monitoring/simulate.py`). It ran from the branch
   `simulate-drift` (`61ab11e`, merged later as PR #29). The real
   check decided **retrain**: "data drift in brightness (PSI 2.96), q_bleed (PSI 0.50), q_changed
   (PSI 1.08), q_hurt (PSI 0.83)". It wrote 9 simulated metrics to Cloud Monitoring, posted "Retraining
   triggered" to Slack and started `model-pipeline-cd`.
2. [Pipeline run 47693015888](https://github.com/DHEEKSHIT11/skinSort/actions/runs/47693015888) was started by that workflow (`workflow_dispatch`, 19:41:47 UTC).
   It ran: CI gate → latest DVC data → train, validate, bias check, select, registry gate → compare
   with the deployed model → push `v24` → deploy without traffic → smoke test → switch → public check.
   The CI gate had nothing to check here: `f2877ca` (PR #28) changed only `mobile/`, so no CI had run on it
   (log: `CI passed on f2877ca: ` with an empty list). The model code on it is that of `8a5318c`, which passed CI.
3. Afterwards, `python -m src.serving.smoke https://skinsortapp.web.app`: all checks passed.

Retraining uses the **latest DVC data version**, not new patient data. Feeding back
dermatologist-reviewed cases (opt-in consent per case) is designed but not built yet: see
[deployment.md, section 10](deployment.md#10-privacy-and-compliance).

### Daily checks on the live queue

| Date (UTC) | Trigger | Run | Result |
|---|---|---|---|
| 2026-12-06 01:13 | manual | [47591974540](https://github.com/DHEEKSHIT11/skinSort/actions/runs/47591974540) | `not-enough-data` (too few cases); nothing triggered; metrics written |
| 2026-12-06 21:03 | **schedule** (daily) | [47701471081](https://github.com/DHEEKSHIT11/skinSort/actions/runs/47701471081) | `not-enough-data`: 4 cases and 4 decisions in the window (minimum 30 / 20); nothing triggered; 7 metrics written |

### Cloud Monitoring (`deploy/setup_monitoring.sh`, `monitoring/cloud/`)

- **Uptime check "SkinSort site":** `/health` on https://skinsortapp.web.app every 5 minutes from several
  regions. It must contain `"model_loaded":true`.
- **Alert policies, by e-mail:** site down or model not loaded; more than 5 server errors in 5 minutes;
  p95 latency above 15 s for 10 minutes; model needs retraining.
- **Dashboard "SkinSort":**
  - requests, latency, errors, instances, memory and uptime;
  - drift, decay and retraining charts from the daily check;
  - a simulated day of history (25 points per chart), shown as "(simulated)" lines.

### Safeguards

- **`main` is protected:** pull requests only, and `model tests` and `data pipeline tests` must pass (the rule is
  not enforced for repository admins).
- **The deploy pipeline's CI gate** stops before anything is published if any CI run on the commit failed. A commit
  on which no CI ran (docs or `mobile/` only) passes it with nothing to check.
- **Deploy approval:** a required reviewer was on for `v22` (approved) and `v23` (its deploy waited until 17:54),
  and has been off since 2026-12-06 for fully automatic deploys (`deploy/approval.sh on|off`).

## Earlier CD runs on `main` (November 2026, before the deploy job)

| Date (UTC) | Trigger | Commit | Run | Result |
|---|---|---|---|---|
| 2026-11-15 23:11 | CI passed after the merge of PR #4 | `1100fb6` | [43773416059](https://github.com/DHEEKSHIT11/skinSort/actions/runs/43773416059) | success: bias FAIL (sex, one threshold) → bias alert step ran; deployed GCS v1 + `skinsort-serving:v1` |
| 2026-11-16 00:06 | CI passed after the merge of PR #7 (bias fix) | `3991f1a` | [43778352428](https://github.com/DHEEKSHIT11/skinSort/actions/runs/43778352428) | success: bias PASS; deployed GCS v2 + `skinsort-serving:v2` |
| 2026-11-16 00:33 | manual (`workflow_dispatch`) | `3991f1a` | [43781045652](https://github.com/DHEEKSHIT11/skinSort/actions/runs/43781045652) | success: bias PASS; deployed GCS v3 + `skinsort-serving:v3`, `latest`; Slack success message delivered |

Every run executed the same steps, all green:

| Step | What it checks or does | Assignment |
|---|---|---|
| Authenticate with GCP (keyless, Workload Identity Federation) | no JSON key; only this repository may act as `skinsort-pipeline` | §7.1 |
| Pull versioned data (DVC) and the GPU-trained backbone | `dvc pull` at the version in `Data-Pipeline/dvc.lock`; backbone from `gs://skinsort-data-asdr/models/backbones/` | §2.1, §8.2 |
| Train, validate, bias check, select, register (gate) | `python -m src.training.pipeline --fail-if-rejected`: out-of-fold training, validation metrics, Fairlearn slicing, selection after bias, MLflow registry gate (AUC ≥ 0.75, calibration ≤ 0.05) | §2.2–2.5, §7.2, §8.3–8.6 |
| Gate against the deployed model | `registry compare-deployed`: not pushed if worse than `latest.json` in GCS (rollback = keep the deployed version) | §7.6 |
| Bias alert | Slack alert when the selected model fails a slice | §7.3 |
| Push the model to GCS (versioned) | `registry push` → `v<N>/`, `latest.json`, `version.txt` | §2.6, §7.4 |
| Push the model to Artifact Registry (versioned package) | generic repository `skinsort-models`, package `skinsort-triage`, version `v<N>` (added after run 3; v3 uploaded by hand) | §2.6, §7.4, §8.7 |
| Build and push the serving image to Artifact Registry | `us-central1-docker.pkg.dev/skinsort-512623/skinsort/skinsort-serving:v<N>` | §7.4, §8.1 |
| Keep reports | selection, bias, evaluation reports, `mlflow.db`, `mlruns/` as run artifacts | §4 |
| Notify | Slack `#pipeline-alerts` on success or failure (`src/notify.py`) | §7.5 |

Key log lines of the second run ([43778352428](https://github.com/DHEEKSHIT11/skinSort/actions/runs/43778352428)):

```
OOF all:      urgent AUC 0.769, recall 0.852, flagged 52.1%
bias check with one global threshold: FAIL ['val/sex']
bias check PASS
skinsort-triage version 1: PROMOTED to production
new model vs deployed v1: OK to deploy
bias result: PASS
NOTIFY: SkinSort model pipeline: success
```

(`version 1` is the fresh MLflow registry on the GitHub runner. In this log the `deployed v1` label is that same
runner number, not the GCS version; it happens to match here, because GCS v1 was the deployed one. The deployed
number is the GCS version below. The third run logged flagged 51.9% and, with one threshold, FAIL `['val/sex', 'val/body_site']`.)

## Google Cloud (project `skinsort-512623`)

Model versions in Cloud Storage (`gs://skinsort-data-asdr/models/skinsort-triage/`), at the time of writing
(2026-12-06); the current state is always in `latest.json`:

```
latest.json      -> gcs_version 27, git_commit 8bed8dc, bias_result PASS, group_thresholds "sex, age_group"
version.txt      -> 27
v1/ ... v27/     (MLflow pyfunc: MLmodel, triage_model.py, fusion + image checkpoints, params.yaml,
                  deployed_thresholds.json from v2 on)
```

Serving image in Artifact Registry (`us-central1-docker.pkg.dev/skinsort-512623/skinsort`):

| Image | Tags | Created (UTC) |
|---|---|---|
| skinsort-serving | `v27`, `latest` | 2026-12-06, CD run 47709100134 |
| skinsort-serving | `v5` … `v26` | 2026-11-16 to 2026-12-06, one per CD run |
| skinsort-serving | `v3` | 2026-11-16 00:50 |
| skinsort-serving | `v2` | 2026-11-16 00:31 |
| skinsort-serving | `v1` | 2026-11-15 23:26 |

There is no `v4` image: run [43786090112](https://github.com/DHEEKSHIT11/skinSort/actions/runs/43786090112) pushed
GCS v4 and then failed at the model-package upload, before the image was built.

Model packages in Artifact Registry (`us-central1-generic.pkg.dev/skinsort-512623/skinsort-models`):

| Package | Version | Content |
|---|---|---|
| skinsort-triage | `v3` | uploaded by hand: the MLflow pyfunc model (same files as GCS `v3/`), 41 MB |
| skinsort-triage | `v5` … `v27` | uploaded by the workflow, one per CD run |

Other artifacts:
- `gs://skinsort-data-asdr/models/backbones/{efficientnet_b3,resnet50,convnext_tiny}/best.pt`: the GPU-trained image
  networks (checksums match the training outputs).
- `gs://skinsort-data-asdr/mlflow/`: backup of the development `mlflow.db` and `mlruns/` (all training runs and
  registered versions).

Model files are not in git (`.gitignore`: `outputs/`, `*.pt`, `mlruns/`, `mlflow.db`, `models/triage_model/`).

## CI (`.github/workflows/model-pipeline-ci.yml`)

Lint (flake8) and 258 unit tests: 248 passed and 10 skipped in the latest run on `main`
([47708805451](https://github.com/DHEEKSHIT11/skinSort/actions/runs/47708805451)). It runs on every pull request, and
on a push when the change touches `src/`, `tests/`, `configs/`, `deploy/`, `docker/`, `params.yaml`, the model
requirements files, `pytest.ini`, `.flake8`, the model-pipeline workflows or `Data-Pipeline/dvc.lock`. CD starts only
after CI passes on `main`.

## Rollback, tested live

This test is from November, before the Cloud Run deploy existed. Today the live site rolls back through Cloud Run
revisions: automatically in `deploy/deploy.sh`, or by hand with
`gcloud run services update-traffic skinsort --region us-central1 --to-revisions <revision>=100`. `rollback-gcs` only
moves `latest.json` and the image's `:latest` tag; Cloud Run keeps serving its fixed `:v<N>` image.

`python -m src.training.registry rollback-gcs --image us-central1-docker.pkg.dev/skinsort-512623/skinsort/skinsort-serving`
moves both the deployed model (GCS `latest.json`) and the serving image's `latest` tag. Run on 2026-11-16 01:14 UTC:

```
before:                 GCS latest.json -> v3    image tags: latest,v3  v2  v1
rollback (one back):    GCS latest.json -> v2 (rolled_back_from 3)    image tags: v3  latest,v2  v1
restore (--to 3):       GCS latest.json -> v3 (rolled_back_from 2)    image tags: latest,v3  v2  v1
```

The automatic part runs in every CD run: `registry compare-deployed` refuses to push a model whose validation AUC is
more than 0.01 below the deployed one (unit-tested in `tests/test_registry.py`).

## Docker: the whole training process runs in the trainer image

```
docker build -f docker/Dockerfile --target trainer -t skinsort-trainer .
docker run --rm --shm-size=2g -v "$PWD:$PWD" -w "$PWD" skinsort-trainer src.training.train --smoke --no-pretrained --backbone resnet18
  -> device cpu, 200 train images, 200 val images
     [resnet18] epoch 1/1  loss 1.033  val urgent AUC 0.505 ...   (smoke check, 2026-11-16)
docker run ... skinsort-trainer                     # default: src.training.pipeline (fusion -> bias -> registry)
```

For the full backbone training the same image is built with CUDA PyTorch (`--build-arg TORCH_INDEX=...`) and run on
the GPU machine (`docker compose -f docker/docker-compose.yml --profile gpu run backbones`).
