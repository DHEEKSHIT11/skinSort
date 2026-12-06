# SkinSort

**Urgency-based triage for teledermatology review queues.**
IE7374 Machine Learning Operations · Team 18 · Northeastern University

> **Academic prototype.** SkinSort is a student project built on public, de-identified research datasets. It is not a medical device, is not FDA-cleared, is not HIPAA-compliant, and must not be used on real patients. Several source datasets are licensed for non-commercial use only.

---

## Overview

Dermatology referrals are usually reviewed first-come, first-served, so a possible melanoma can wait behind dozens of harmless moles. SkinSort reorders that line.

1. A patient creates an account, sends a smartphone photo of a skin lesion and answers six questions: itch and pain on a 0–10 scale; grown, changed colour or shape, bled, raised as yes / no / not sure. Sex and age are optional.
2. An image-quality check flags blurry, dark or washed-out photos and asks for a retake; the patient can still send the photo.
3. A multimodal model (image + answers) outputs calibrated probabilities for **routine / priority / urgent**.
4. A safety rule promotes any case with `P(urgent) ≥ τ` to urgent. When the patient gives sex and age, their group's own threshold is used (bias mitigation).
5. Cases enter a dermatologist-only review queue sorted by urgency, with aging so routine cases are never stuck.
6. The dermatologist reviews **every** case. The decision is stored next to the model's tier and used to watch for model decay.

The patient never sees a score, position, or diagnosis. SkinSort does not replace the doctor — it decides which case the doctor opens next.

The course focus is the full MLOps lifecycle: versioned data, tracked experiments, cloud serving, CI/CD, monitoring, and automatic, gated retraining.

---

## Architecture

```mermaid
flowchart LR
    P[Patient: website or Flutter app] --> H[Firebase Hosting<br/>skinsortapp.web.app]
    D[Dermatologist browser] --> H
    H --> RUN[Cloud Run service skinsort<br/>FastAPI API + web pages + model]
    RUN --> AUTH[Firebase Authentication]
    RUN --> FS[(Firestore<br/>cases, decisions, accounts)]
    RUN --> PH[(Cloud Storage<br/>private case photos)]
    RUN --> CM[Cloud Monitoring<br/>uptime, alerts, dashboard]
    GH[Merge to main] --> GA[GitHub Actions<br/>CI → train → gates → image → deploy]
    GA --> REG[(GCS model registry<br/>skinsort-triage/vN)]
    GA --> AR[Artifact Registry<br/>skinsort-serving:vN] --> RUN
    FS --> MON[Daily model-monitoring<br/>drift + decay]
    MON -->|threshold crossed| GA
```

| Component | Role |
|---|---|
| **Firebase Hosting** (https://skinsortapp.web.app) | Public address; forwards every request to Cloud Run (`firebase.json`) |
| **Cloud Run** service `skinsort` (us-central1) | One container with the FastAPI API, the patient and dermatologist web pages and the triage model; scales to zero |
| **Flutter app** (`mobile/`) | Patient app for iOS and Android, using the same API as the website |
| **Firebase Authentication** | Email/password sign-in; patients sign up, dermatologists get the `doctor` role from an admin |
| **Firestore** | Cases, model tiers, dermatologists' decisions, accounts and phones |
| **Cloud Storage** | Private case-photo bucket; DVC data remote, model registry (`gs://skinsort-data-asdr/models/`) and MLflow backup |
| **Artifact Registry** | Versioned serving images (`skinsort-serving:vN`) and model packages |
| **GitHub Actions** | CI (lint, tests), CD (train, validate, bias check, gates, image, deploy) and the daily model monitoring; keyless login to GCP (Workload Identity Federation) |
| **GCP VM with a GPU** | Trains the image backbones; the CD downloads them from GCS |
| **MLflow** | Experiment tracking and model registry during training |
| **DVC** (GCS remote) | Data versioning and the reproducible data pipeline (`Data-Pipeline/`) |
| **Cloud Monitoring** | Uptime check, 4 alert policies, dashboard, drift and decay metrics |
| **Prometheus + Grafana** | The same service monitored locally (`docker compose up`, [monitoring/README.md](monitoring/README.md)) |

### Queue logic

```
tier  = urgent                         if P(urgent) >= tau   # safety rule (tau per sex / age group when given)
      = the more likely of routine and priority, otherwise

score = base[tier] + urgent_weight * P(urgent) + aging_per_day * days_waiting
```

A higher score is reviewed earlier; ties go to the case that arrived first (`src/queue/ranker.py`). The queue is ranked again from the stored open cases on every request, so nothing is lost on a restart (Firestore in the cloud, SQLite locally). `base` (urgent 100, priority 50, routine 0), `urgent_weight` (30) and `aging_per_day` (12) are in `configs/queue.yaml`; `aging_per_day` was chosen in the clinic simulation ([docs/queue_simulation.md](docs/queue_simulation.md)). `tau` is fitted out-of-fold during training and ships inside the model. If the model is down, the case is still saved, as tier priority with `P(urgent)` 0, and rises with its waiting time like any other case.

---

## Datasets

| Dataset | Size | Image type | Role | License |
|---|---|---|---|---|
| [ISIC Archive](https://www.isic-archive.com) | 9,115 (capped subset per diagnosis group) | Dermoscopic | Main training data | CC-0 / CC-BY / CC-BY-NC (per image) |
| [HAM10000](https://doi.org/10.7910/DVN/DBW86T) | 10,015 | Dermoscopic | Extra training data, de-duplicated against ISIC | CC BY-NC 4.0 |
| [PAD-UFES-20](https://doi.org/10.17632/zr7vgbcyr2.1) | 2,285 | Smartphone | Patient answers (stage-2 training) + phone-photo test set | CC BY 4.0 |
| [Fitzpatrick17k](https://github.com/mattgroh/fitzpatrick17k) | 3,885 (of 16,536; most image links are dead) | Clinical | Held-out skin-tone fairness evaluation only | Non-commercial research |

Sizes are the rows of the processed `dataset.csv` (25,300 in total). Fitzpatrick17k images are hosted by third parties and are **not** redistributed by this repo. All datasets are credited here and in the final report.

### Diagnosis → urgency mapping

| Diagnosis | Tier |
|---|---|
| Melanoma | Urgent |
| Squamous cell carcinoma | Urgent |
| Basal cell carcinoma | Priority |
| Actinic keratosis | Priority |
| Nevi and other benign lesions | Routine |

The mapping is versioned in `configs/urgency_mapping.yaml` and recorded with every training run. It is still a draft (version `0.1-draft`): it has not been checked against a published clinical source, which a real deployment would need.

---

## Data Pipeline

```mermaid
flowchart TD
    S[ISIC · HAM10000 · PAD-UFES-20 · Fitzpatrick17k] --> RAW[Raw data, DVC-versioned<br/>GCS remote]
    RAW --> V[Schema & quality validation]
    V --> H[Harmonize schema + urgency mapping]
    H --> D[De-duplicate ISIC ↔ HAM<br/>ID + pHash]
    D --> PRE[Preprocess: resize, color norm, encode metadata]
    PRE --> SPL[Grouped split by patient / lesion]
    SPL --> OUT[train / val / test<br/>+ PAD phone test<br/>+ Fitz17k fairness set]
```

- **Ingest:** one script per source, with checksums.
- **Validation:** columns, image integrity, and label sanity; the pipeline halts on failure.
- **De-duplication:** ID match plus perceptual hash to stop train/test leakage.
- **Splits:** ~70/15/15, grouped by patient/lesion. An automated test fails on any overlap. Test sets are frozen across retrains.
- **Class imbalance:** urgent cases are up-weighted during training.
- **Augmentation:** blur, crop, and brightness jitter to mimic phone photos.

Storage: locally the data sits in `Data-Pipeline/data/` (`raw/` → `interim/` → `processed/`), and the split is a column of `processed/dataset.csv`. DVC pushes it to `gs://skinsort-data-asdr/dvc-store`. Git holds only code and the DVC pointers (`Data-Pipeline/data/raw.dvc` for the raw data, `Data-Pipeline/dvc.lock` for every stage output).

**Full documentation, setup steps and results for the data pipeline (including schema validation, anomaly alerts and bias analysis): [Data-Pipeline/README.md](Data-Pipeline/README.md).**

---

## Model

Two-stage training:

1. **Image stage:** learn lesion recognition from the large dermoscopic pool (ISIC + HAM10000).
2. **Fusion stage:** add the patient-answer branch using PAD-UFES-20. Missing answers are passed as explicit "missing" indicators, never imputed.

Outputs are calibrated so `P(urgent)` can drive queue ordering. A photo-only baseline is kept for comparison; if answers don't help, we report that.

### Model pipeline

Final write-up: [docs/model_pipeline_report.md](docs/model_pipeline_report.md) (working log: [docs/model_pipeline_plan.md](docs/model_pipeline_plan.md)). All settings are in `params.yaml`; every run is tracked in MLflow (`mlflow ui --backend-store-uri sqlite:///mlflow.db`) and tagged with the DVC data version.

| Step | Command | Output |
|---|---|---|
| Train image backbones (GPU VM) | `python -m src.training.train` | `outputs/models/<backbone>/best.pt` |
| Phone model with out-of-fold threshold | `python -m src.training.fit_final --image-checkpoint outputs/models/efficientnet_b3/best.pt --trained-on train --name fusion_oof` | `outputs/models/fusion_oof/`, `outputs/evaluation/fusion_oof/` |
| Validate an image model on a hold-out set | `python -m src.training.evaluate --checkpoint ... --val-split val --test-split test --target urgent_recall_target --name image_main` | metrics, confusion matrix, calibration plot |
| Bias check (Fairlearn slicing) + mitigation | `python -m src.training.bias --name fusion_oof --include-val` | `outputs/bias/<name>/` report + charts |
| Hyperparameter tuning (Hyperopt TPE) | `python -m src.training.tune --image-checkpoint ...` | `outputs/tuning/` |
| Sensitivity (SHAP) / robustness / thresholds | `python -m src.training.explain --checkpoint ...`, `python -m src.training.analysis --checkpoint ...` | `outputs/explain/`, `outputs/analysis/` |
| Model selection after bias check | `python -m src.training.select_model` | `outputs/selection/` comparison charts + `model_selection.md` |
| Registry: register (gate), rollback, export, push | `python -m src.training.registry register --from-selection outputs/selection/model_selection.json` | MLflow `skinsort-triage@production` |
| Everything after the GPU step | `python -m src.training.pipeline` | fit_final (reweighted) → bias + mitigation → select → registry → export → figures (`docs/figures/`) |
| Serve | `docker compose -f docker/docker-compose.yml up --build` | `POST localhost:8080/triage` |

Deployed model (built and deployed by the CD workflow; v27 at the time of writing, `gs://skinsort-data-asdr/models/skinsort-triage/v27/` and `skinsort-serving:v27` in Artifact Registry; the current version is in `gs://skinsort-data-asdr/models/skinsort-triage/latest.json`): `fusion_oof_rw` — efficientnet_b3 image features + the 6 answers, fusion head reweighted by sex × body site (Kamiran & Calders), threshold fitted out-of-fold on 1,946 phone photos (209 urgent), and per-group urgent thresholds for sex and age group (bias mitigation, used when the intake sends sex / age). Serving applies the data pipeline's preprocessing (centre crop, Shades-of-Gray) to raw uploads. Proof of the CD runs, GCS versions and image tags: [docs/model_pipeline_evidence.md](docs/model_pipeline_evidence.md).

| | Main test (dermoscopy, image model) | Phone test (`pad_test`), one threshold | Phone test, as deployed (per-group thresholds) |
|---|---|---|---|
| Urgent recall | 0.873 (target 0.90) | 0.743 (target 0.85) | **0.857** (target 0.85) ✅ |
| Photos flagged | 32% | 49% | about 60% |
| Calibration error | 0.031 ✅ | 0.021 ✅ | 0.021 ✅ |
| Urgent AUC | 0.934 | 0.694 | 0.694 |

Bias (out-of-fold phone photos, Fairlearn slicing by sex, age group, body site, skin tone; the same in every CD run from v22 to v27): as deployed, with the per-group thresholds, all four slices pass (urgent-recall gaps: sex 0.023, age group 0.037, body site 0.045, skin tone 0.046; limit 0.05). With one global threshold, sex always fails, and body site sits at the limit: it passes or fails depending on the retrain (gap 0.050 to 0.078; see [the report](docs/model_pipeline_report.md), section 5). The cost: 62% of photos are flagged instead of 52%, for an out-of-fold urgent recall of 0.91. Known limits: `pad_test` has 34 SCC and 1 melanoma among its 35 urgent photos; the model leans on missing-answer patterns from how PAD-UFES-20 was collected (recall ≈ 0.80 on fully answered photos). Charts: [docs/figures](docs/figures/README.md).

---

## Repository Structure

```
skinsort/
├── .github/workflows/   # CI (model tests, data pipeline tests), CD (train → deploy), daily model monitoring
├── .dvc/                # DVC config: the data remote in GCS (used by Data-Pipeline/)
├── Data-Pipeline/       # data pipeline: ingestion, preprocessing, DVC stages, Airflow DAG, tests
├── configs/             # queue ranking, photo check, monitoring thresholds and drift reference, urgency mapping
├── deploy/              # one-time cloud setup, deploy, monitoring setup, approval switch
├── docker/              # Dockerfile: trainer and serving images
├── docs/                # API, deployment guide, pipeline report and evidence, figures
├── hosting/             # Firebase Hosting's public folder (robots.txt); the forwarding to Cloud Run is in firebase.json
├── iteration1/          # first-iteration baselines and queue-ranking notes (kept for the report)
├── mobile/              # Flutter patient app (iOS and Android)
├── monitoring/          # Prometheus / Grafana (local) and Cloud Monitoring (cloud) definitions
├── src/
│   ├── data/            # photo preprocessing shared with the data pipeline
│   ├── intake/          # photo quality check
│   ├── models/          # image encoder, answers branch, fusion model
│   ├── monitoring/      # drift, decay, retraining trigger, simulation
│   ├── queue/           # ranking, case stores (SQLite / Firestore), queue views
│   ├── serving/         # FastAPI app, web pages, sign-in, smoke test
│   └── training/        # training, evaluation, bias, selection, registry
├── tests/               # unit and integration tests
├── docker-compose.yml   # local stack: API, Prometheus, Grafana, trainer
├── firebase.json        # Firestore rules, Hosting and emulator settings
├── params.yaml          # training parameters
└── requirements*.txt    # model, dev and monitoring dependencies
```

---

## Getting Started

### Prerequisites

- Python 3.11 (pinned pandas 3.1 needs it)
- Docker and Docker Compose
- DVC with the GCS extra (`pip install "dvc[gs]"`)
- Google Cloud SDK, authenticated with an account that has access to the project bucket

### Setup

```bash
git clone https://github.com/DHEEKSHIT11/skinSort.git
cd skinSort

# model pipeline and serving (the same install as CI)
python3.11 -m venv .venv-model
source .venv-model/bin/activate    # Windows: .venv-model\Scripts\activate
pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0 torchvision==0.29.2
pip install -r requirements-dev.txt

# the data pipeline has its own environment (.venv, Data-Pipeline/requirements-dev.txt): see Data-Pipeline/README.md

gcloud auth application-default login
cd Data-Pipeline && dvc pull dvc.yaml && cd ..   # processed data (~0.9 GB) at the version in Data-Pipeline/dvc.lock
```

### Run the pipeline

```bash
(cd Data-Pipeline && dvc repro)     # data pipeline: re-runs only the stages that changed
python -m src.training.pipeline     # model pipeline (needs outputs/models/<backbone>/best.pt from the GPU run)
```

### Run the stack locally

```bash
docker compose -f docker/docker-compose.yml up --build   # model trainer, then the triage API on :8080
docker run --rm --shm-size=2g -v "$PWD:$PWD" -w "$PWD" skinsort-trainer src.training.train   # image backbones in the same container
```

On a GPU machine, build the trainer with CUDA PyTorch and run the backbone training there:
`TORCH_INDEX=https://download.pytorch.org/whl/<cuda version> docker compose -f docker/docker-compose.yml --profile gpu run backbones`.

The root `docker-compose.yml` runs the whole stack locally: the API with the exported model, Prometheus and Grafana (`docker compose up`, see [monitoring/README.md](monitoring/README.md)), plus the trainer (`--profile train`, `--profile gpu`). The data pipeline's DVC stages live in `Data-Pipeline/dvc.yaml`.

The API used by the web pages and the mobile app (Firebase sign-in, patient endpoints, push
notifications, server settings) is described in [docs/api.md](docs/api.md).

### Tests

```bash
pytest tests/                       # model pipeline and serving: 258 tests on synthetic data
flake8 src tests
(cd Data-Pipeline && pytest)        # data pipeline, in its own environment
```

In CI, 248 pass and 10 are skipped: the Firestore emulator tests and a few that need model files.

---

## CI/CD

**Code releases**

```mermaid
flowchart TD
    PR[Pull request] --> CI[GitHub Actions:<br/>model tests · data pipeline tests]
    CI -->|fail| B[Block merge + Slack alert]
    CI -->|pass| MG[Merge → CI gate → train, gates, build image]
    MG --> AR[Push to Artifact Registry]
    AR --> STG[Deploy Cloud Run revision<br/>with no traffic]
    STG --> HC{Health check +<br/>smoke test}
    HC -->|fail| RB[Keep previous revision + Slack alert]
    HC -->|pass| PROD[Shift traffic → check skinsortapp.web.app]
    PROD -->|fail| RB
```

**Model releases** (`.github/workflows/model-pipeline-ci.yml` for tests, `model-pipeline-cd.yml` for the GCP pipeline)

1. Every PR: lint and unit tests for the model code and the data pipeline (`model tests`, `data pipeline tests`); a failure sends a Slack alert. `main` is protected: a pull request whose two checks passed is required (no force-push, no deleting; repository admins can bypass it).
2. After CI passes on a push to `main` that changes `src/`, `tests/`, `configs/`, `deploy/`, `docker/`, `params.yaml`, `requirements-model.txt`, `requirements-dev.txt`, `pytest.ini`, `.flake8`, `.github/workflows/model-pipeline-*.yml` or `Data-Pipeline/dvc.lock` (a merge that changes only docs, `mobile/` or `monitoring/` starts nothing), or on a manual run (skipped if GCP secrets are not set), `model-pipeline-cd.yml` first waits for every other CI run on that commit and stops if any failed, so nothing is published. Then it logs in to GCP without a key (Workload Identity Federation, as the data pipeline's service account `skinsort-pipeline`, only for this repository), then: pull the DVC data version pinned in `Data-Pipeline/dvc.lock` and the GPU-trained backbone from GCS, then `python -m src.training.pipeline`: out-of-fold training of the phone model → bias check on the model as deployed (per-group thresholds) → model selection → registry gate on validation metrics (AUC ≥ 0.75, calibration ≤ 0.05).
3. Compare with the deployed model (`gs://.../skinsort-triage/latest.json`): validation AUC may not drop more than 0.01. If it drops more, nothing is pushed, so the deployed version stays.
4. A bias gap above `bias.max_recall_gap` sends an alert to Slack (`#pipeline-alerts`, the same channel as the data pipeline alerts, posted by the "SkinSort Model Pipeline" Slack app).
5. Push the model to GCS (versioned), the same model as a versioned package to Artifact Registry (`skinsort-models`), and the serving image to Artifact Registry; Slack message on success or failure (optional email copy). `python -m src.training.registry rollback-gcs --image us-central1-docker.pkg.dev/skinsort-512623/skinsort/skinsort-serving` moves the registry pointer (`latest.json`) and the image's `latest` tag back one version; it does not change what Cloud Run serves (site rollback: [docs/deployment.md, section 8](docs/deployment.md#8-rollback)).
6. Deploy (job `deploy`, GitHub environment `production`, `deploy/deploy.sh`): the image goes to Cloud Run (service `skinsort`, us-central1) as a new revision with no traffic; `python -m src.serving.smoke` checks it (the model loads and scores a photo, every page loads, sign-in rules hold); traffic moves to it; the public address https://skinsortapp.web.app is checked again, and traffic goes back to the previous revision if that fails. Slack reports the result either way. An optional human approval before this step (`deploy/approval.sh on|off`) is off since 2026-12-06, so deploys run automatically.
7. Monitoring and retraining (`.github/workflows/model-monitoring.yml`, daily): data drift (at least 2 inputs with PSI > 0.25; the inputs are the photo measurements, age, sex and answers, compared with the training photos), prediction drift (urgent share shifted by more than 0.20) and model decay (urgent recall below 0.70 from the dermatologists' decisions, with at least 10 urgent decisions); thresholds in `configs/monitoring.yaml`. An override rate above 0.60 only sends a warning. When one is crossed: Slack "retraining triggered" and `model-pipeline-cd` starts. It retrains on the DVC data version pinned on `main` (not on new patient cases) and deploys only if the new model passes the same gates. The service itself is watched by Cloud Monitoring (uptime check, 4 alert policies, dashboard: `monitoring/cloud/`).

**Setting it up from scratch, verifying it, rollback, privacy and compliance, and the video walkthrough: [docs/deployment.md](docs/deployment.md).** One command creates the cloud side: `deploy/setup_gcp.sh`.

Live since 2026-11-15: three green CD runs on `main` published v1–v3 to GCS and Artifact Registry. Since 2026-12-05 the pipeline also deploys to Cloud Run on every merge that changes the paths in step 2, and on 2026-12-06 a retrain started by simulated drift (`simulate = drift`) deployed v24 with no human step ([evidence](docs/model_pipeline_evidence.md)). At the time of writing the site serves v27. Image backbones need a GPU and are trained on the GCP VM, not in GitHub Actions; the CD downloads them from `gs://skinsort-data-asdr/models/backbones/`. Nothing reaches the live site without passing CI on the protected `main`, the model gates and the smoke test, and a failed public check rolls back. The site: https://skinsortapp.web.app (Firebase Hosting in front of Cloud Run).

---

## Monitoring

| Question | Signals | Where |
|---|---|---|
| Is the site up, with its model? | Uptime check on `/health` every 5 minutes; it must report `"model_loaded":true` | Cloud Monitoring |
| Is the service healthy? | Requests by status, p50 / p95 response time, 5xx errors, instances, memory. Alerts: more than 5 server errors in 5 minutes; p95 above 15 s for 10 minutes (set well above the < 2 s scoring target, so a ~35 s cold start does not alert) | Cloud Monitoring |
| Have the inputs drifted? | PSI of photo brightness, contrast and sharpness, age, sex and the six answers vs the training photos | daily `model-monitoring` |
| Is the model behaving normally? | Share of cases flagged urgent vs the validation share | daily `model-monitoring` |
| Do doctors agree? | Urgent recall and precision from the dermatologists' decisions; override rate | daily `model-monitoring` |
| Is anyone waiting too long? | Open cases per tier, age of the oldest case, cases scored by the fallback (`GET /metrics`) | Prometheus + Grafana (local stack) |

Only data drift (at least 2 inputs with PSI > 0.25), prediction drift (urgent share shifted by more than 0.20) and decay (urgent recall below 0.70, with at least 10 urgent decisions) start retraining, followed by the gated model release above. An override rate above 0.60 is a warning only. Live cases have no fairness check (skin type is not asked); fairness is checked when the model is trained, by the bias check above. Thresholds: `configs/monitoring.yaml`; details: [docs/deployment.md, sections 6 and 7](docs/deployment.md#6-logs-and-monitoring-the-service).

---

## Targets & Acceptance Criteria

| Metric | Target |
|---|---|
| Urgent recall, main test set | ≥ 90% |
| Urgent recall, PAD-UFES-20 phone photos | ≥ 85% |
| Calibration error | ≤ 5% |
| Urgent-recall gap across skin tones | ≤ 5 points |
| Time to score a case | < 2 s |
| Clinic simulation | Urgent cases reviewed ≥ 2× faster than FIFO; no routine case waits beyond a set cap (e.g. 30 days) |

| Area | Accepted when |
|---|---|
| Model | Recall and fairness targets met |
| System | Sub-2 s scoring; fallback mode tested |
| Data | Automated no-overlap check passes |
| MLOps | Pipeline reproducible; monitoring live; retraining loop demonstrated end to end |
| Safety | No score or diagnosis is ever shown to the patient |

---

## Timeline

| Dates (2026) | Phase |
|---|---|
| Sep 6 – Sep 19 | Team formation & ideation |
| Sep 20 – Oct 4 | Scoping & design; GitHub, GCP, DVC, MLflow setup |
| Oct 5 – Oct 18 | Data pipeline |
| Oct 19 – Nov 1 | Photo-only baseline |
| Nov 2 – Nov 15 | Fusion model, calibration, phone-photo & fairness tests |
| Nov 16 – Nov 22 | Queue logic, fallback, API, Docker |
| Nov 23 – Nov 29 | GCP deployment, web pages |
| Nov 30 – Dec 4 | Monitoring, simulated corrections, retraining loop |
| Dec 5 – Dec 7 | Final testing, clinic simulation, report |
| **Dec 8** | **Final presentation** |

The optional LLM intake assistant from the project plan (asking the questions and producing a patient-confirmed summary) was not built.

---

## Privacy, Licensing & Regulation

- All training and evaluation data is public and de-identified by the original publishers.
- The live demo is not meant for real patients. Anyone can create an account on it, so it stores whatever test users send: photos, answers, account e-mail and name. Demo cases use public images with made-up or PAD-UFES-20 answers.
- HAM10000 and parts of ISIC are non-commercial; this project is strictly academic.
- A real deployment would require encryption, access control, audit logging, and a HIPAA BAA with the cloud provider, and would likely need FDA review as clinical decision support. What is in place today (encryption, access control, opt-in consent for training) and what is still missing: [docs/deployment.md, section 10](docs/deployment.md#10-privacy-and-compliance).

---

## Team

| Member |
|---|
| Bala Asrith Chavala |
| Dheepak Karan Elumalai Santhakumari |
| Elenta Suzan Jacob |
| Karuniya Premnath |
| Rahul Gudivada |
| Sai Dheekshit Reddy Antham |

---

## Acknowledgements

ISIC Archive · HAM10000 (Tschandl et al.) · PAD-UFES-20 (Pacheco et al.) · Fitzpatrick17k (Groh et al.) · IE7374 course staff, Northeastern University.
