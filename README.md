# SkinSort

**Urgency-based triage for teledermatology review queues.**
IE7374 Machine Learning Operations · Team 18 · Northeastern University

> **Academic prototype.** SkinSort is a student project built on public, de-identified research datasets. It is not a medical device, is not FDA-cleared, is not HIPAA-compliant, and must not be used on real patients. Several source datasets are licensed for non-commercial use only.

---

## Overview

Dermatology referrals are usually reviewed first-come, first-served, so a possible melanoma can wait behind dozens of harmless moles. SkinSort reorders that line.

1. A patient uploads a smartphone photo of a skin lesion and answers four questions (duration, change, itch/pain/bleeding, other similar spots).
2. An image-quality gate rejects blurry or dark photos and asks for a retake.
3. A multimodal model (image + answers) outputs calibrated probabilities for **routine / priority / urgent**.
4. A safety rule promotes any case with `P(urgent) ≥ τ` to urgent.
5. Cases enter a dermatologist-only review queue sorted by urgency, with aging so routine cases are never stuck.
6. The dermatologist reviews **every** case; disagreements are logged and feed retraining.

The patient never sees a score, position, or diagnosis. SkinSort does not replace the doctor — it decides which case the doctor opens next.

The course focus is the full MLOps lifecycle: versioned data, tracked experiments, cloud serving, CI/CD, monitoring, and a human-approved retraining loop.

---

## Architecture

```mermaid
flowchart LR
    P[Patient browser] --> W[Web app + Clinician dashboard<br/>Cloud Run]
    C[Clinician browser] --> W
    W --> A[Triage API<br/>FastAPI on Cloud Run]
    A --> M[Model inference container]
    A --> SQL[(Cloud SQL<br/>Postgres)]
    A --> GCS[(Cloud Storage)]
    A -- /metrics --> PG[Prometheus + Grafana]
    M --> PG
    SQL -- overrides --> R[Retraining job<br/>Vertex AI]
    GCS --> R
    R --> ML[MLflow tracking + registry]
    ML -- approved version --> M
    GH[GitHub] --> GA[GitHub Actions] --> AR[Artifact Registry] --> W
```

| Component | Role |
|---|---|
| **Web app** (Cloud Run) | Patient upload page and dermatologist dashboard; scales to zero |
| **Triage API** (FastAPI, Cloud Run) | Receives cases, stores them, calls the model, computes queue keys, exposes metrics |
| **Inference service** (Docker) | Serves the production model; deployable independently of the API |
| **Cloud Storage** | Uploaded photos and all dataset versions (raw / processed / splits) |
| **Cloud SQL** (PostgreSQL) | Cases, tiers, queue keys, clinician decisions, overrides |
| **Vertex AI** | On-demand GPU training and retraining jobs |
| **MLflow** | Experiment tracking and model registry |
| **DVC** (GCS remote) | Data versioning and reproducible pipeline |
| **GitHub Actions + Artifact Registry** | CI (lint, tests, data checks) and image builds |
| **Prometheus + Grafana** | System, data-drift, model and fairness monitoring with alerts |

### Queue logic

```
tier = URGENT              if P(urgent) >= tau      # safety override
     = argmax(P)           otherwise

key  = BASE[tier] + w * P(urgent) - alpha * arrival_time
```

Cases sit in a max-heap backed by Cloud SQL (nothing is lost on restart). If the model service is unavailable, cases are saved and queued FIFO. `tau`, `BASE`, `w`, and `alpha` live in `configs/` and are tuned during testing.

---

## Datasets

| Dataset | Size | Image type | Role | License |
|---|---|---|---|---|
| [ISIC Archive](https://www.isic-archive.com) | ~70k (subset) | Dermoscopic | Main training data | CC-0 / CC-BY / CC-BY-NC (per image) |
| [HAM10000](https://doi.org/10.7910/DVN/DBW86T) | 10,015 | Dermoscopic | Extra training data, de-duplicated against ISIC | CC BY-NC 4.0 |
| [PAD-UFES-20](https://doi.org/10.17632/zr7vgbcyr2.1) | ~2,300 | Smartphone | Patient answers (stage-2 training) + phone-photo test set | CC BY 4.0 |
| [Fitzpatrick17k](https://github.com/mattgroh/fitzpatrick17k) | ~16,500 | Clinical | Held-out skin-tone fairness evaluation only | Non-commercial research |

Fitzpatrick17k images are hosted by third parties and are **not** redistributed by this repo. All datasets are credited here and in the final report.

### Diagnosis → urgency mapping (draft)

| Diagnosis | Tier |
|---|---|
| Melanoma | Urgent |
| Squamous cell carcinoma | Urgent |
| Basal cell carcinoma | Priority |
| Actinic keratosis | Priority |
| Nevi and other benign lesions | Routine |

The mapping is versioned in `configs/` and recorded with every training run. It will be validated against a published clinical source before final submission.

---

## Data Pipeline

```mermaid
flowchart TD
    S[ISIC · HAM10000 · PAD-UFES-20 · Fitzpatrick17k] --> RAW[GCS raw + DVC version]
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

GCS layout: `raw/` → `processed/` → `splits/`. Git holds only code and `.dvc` pointers.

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

Deployed model (built by the CD workflow, `gs://skinsort-data-asdr/models/skinsort-triage/v3/` and `skinsort-serving:v3` in Artifact Registry): `fusion_oof_rw` — efficientnet_b3 image features + the 6 answers, fusion head reweighted by sex × body site (Kamiran & Calders), threshold fitted out-of-fold on 1,946 phone photos (209 urgent), and per-group urgent thresholds for sex and age group (bias mitigation, used when the intake sends sex / age). Serving applies the data pipeline's preprocessing (centre crop, Shades-of-Gray) to raw uploads. Proof of the CD runs, GCS versions and image tags: [docs/model_pipeline_evidence.md](docs/model_pipeline_evidence.md).

| | Main test (dermoscopy, image model) | Phone test (`pad_test`), one threshold | Phone test, as deployed (per-group thresholds) |
|---|---|---|---|
| Urgent recall | 0.873 (target 0.90) | 0.743 (target 0.85) | **0.857** (target 0.85) ✅ |
| Photos flagged | 32% | 49% | 61% |
| Calibration error | 0.031 ✅ | 0.021 ✅ | 0.021 ✅ |
| Urgent AUC | 0.934 | 0.694 | 0.694 |

Bias (out-of-fold phone photos, Fairlearn slicing by sex, age group, body site, skin tone): with one threshold the sex gap is 0.069 (limit 0.05, FAIL); as deployed all four slices pass (sex 0.012, age 0.038, body site 0.045, skin tone 0.039), at the cost of flagging 62% of photos instead of 52%. Known limits: `pad_test` has 34 SCC and 1 melanoma among its 35 urgent photos; the model leans on missing-answer patterns from how PAD-UFES-20 was collected (recall ≈ 0.80 on fully answered photos). Charts: [docs/figures](docs/figures/README.md).

---

## Repository Structure

```
skinsort/
├── .github/workflows/   # CI (model tests, data pipeline tests), CD (train → deploy), daily model monitoring
├── .dvc/                # DVC config: the data remote in GCS (used by Data-Pipeline/)
├── Data-Pipeline/       # data pipeline: ingestion, preprocessing, DVC stages, Airflow DAG, tests
├── configs/             # queue ranking, photo check, monitoring thresholds and drift reference
├── deploy/              # one-time cloud setup, deploy, monitoring setup, approval switch
├── docker/              # Dockerfile: trainer and serving images
├── docs/                # API, deployment guide, pipeline report and evidence, figures
├── hosting/             # Firebase Hosting: skinsortapp.web.app forwards to Cloud Run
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

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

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
pytest tests/                       # model pipeline (76 tests, synthetic data)
flake8 src tests
(cd Data-Pipeline && pytest)        # data pipeline
```

---

## CI/CD

**Code releases**

```mermaid
flowchart TD
    PR[Pull request] --> CI[GitHub Actions:<br/>model tests · data pipeline tests]
    CI -->|fail| B[Block merge + Slack alert]
    CI -->|pass| MG[Merge → train, gate, build image]
    MG --> AR[Push to Artifact Registry]
    AR --> OK{Approve deploy?<br/>environment production}
    OK -->|approved| STG[Deploy Cloud Run revision<br/>with no traffic]
    STG --> HC{Health check +<br/>smoke test}
    HC -->|fail| RB[Keep previous revision + Slack alert]
    HC -->|pass| PROD[Shift traffic → check skinsortapp.web.app]
    PROD -->|fail| RB
```

**Model releases** (`.github/workflows/model-pipeline-ci.yml` for tests, `model-pipeline-cd.yml` for the GCP pipeline)

1. Every PR: lint and unit tests for the model code and the data pipeline (`model tests`, `data pipeline tests`); a failure sends a Slack alert. `main` is protected: changes arrive only through a pull request whose two checks passed (no force-push, no deleting).
2. After CI passes on `main` (or a manual run; skipped if GCP secrets are not set), `model-pipeline-cd.yml` first waits for every other CI run on that commit and stops if any failed, so nothing is published. Then it logs in to GCP without a key (Workload Identity Federation, as the data pipeline's service account `skinsort-pipeline`, only for this repository), then: pull the DVC data and the GPU-trained backbone from GCS, then `python -m src.training.pipeline`: out-of-fold training of the phone model → bias check on the model as deployed (per-group thresholds) → model selection → registry gate on validation metrics (AUC ≥ 0.75, calibration ≤ 0.05).
3. Compare with the deployed model (`gs://.../skinsort-triage/latest.json`, validation AUC may not drop more than 0.01); if the new one is worse nothing is pushed, so the deployed version stays.
4. A bias gap above `bias.max_recall_gap` sends an alert to Slack (`#pipeline-alerts`, the same channel as the data pipeline alerts, posted by the "SkinSort Model Pipeline" Slack app).
5. Push the model to GCS (versioned), the same model as a versioned package to Artifact Registry (`skinsort-models`), and the serving image to Artifact Registry; Slack message on success or failure (optional email copy). Manual rollback of the model and the image: `python -m src.training.registry rollback-gcs --image us-central1-docker.pkg.dev/skinsort-512623/skinsort/skinsort-serving` (tested live).
6. Deploy (job `deploy`, GitHub environment `production`, `deploy/deploy.sh`): the image goes to Cloud Run (service `skinsort`, us-central1) as a new revision with no traffic; `python -m src.serving.smoke` checks it (the model loads and scores a photo, every page loads, sign-in rules hold); traffic moves to it; the public address https://skinsortapp.web.app is checked again, and traffic goes back to the previous revision if that fails. Slack reports the result either way. A human approval before this step can be switched on or off with `deploy/approval.sh`.
7. Monitoring and retraining (`.github/workflows/model-monitoring.yml`, daily): data drift (PSI of photo measurements, age, sex and answers vs the training photos), prediction drift and model decay (urgent recall from the dermatologists' decisions), thresholds in `configs/monitoring.yaml`. When one is crossed: Slack "retraining triggered" and `model-pipeline-cd` starts (it deploys only if the new model is at least as good). The service itself is watched by Cloud Monitoring (uptime check, alert policies, dashboard: `monitoring/cloud/`).

**Setting it up from scratch, verifying it, rollback, privacy and compliance, and the video walkthrough: [docs/deployment.md](docs/deployment.md).** One command creates the cloud side: `deploy/setup_gcp.sh`.

Live since 2026-11-15: three green CD runs on `main` deployed v1–v3. Since 2026-12-05 the pipeline also deploys to Cloud Run on every merge, and on 2026-12-06 a drift-triggered retrain deployed v24 with no human step ([evidence](docs/model_pipeline_evidence.md)). Image backbones need a GPU and are trained on the GCP VM, not in GitHub Actions; the CD downloads them from `gs://skinsort-data-asdr/models/backbones/`. With `main` protected and the deploy waiting for approval, nothing reaches the live site without passing CI and a human sign-off. The site: https://skinsortapp.web.app (Firebase Hosting in front of Cloud Run).

---

## Monitoring

| Question | Signals |
|---|---|
| Is the system working? | Request volume, p95 latency (target < 2 s), error rate, FIFO-fallback events |
| Has the input drifted? | Brightness, sharpness, color, and patient-answer distributions vs. training data |
| Is the model behaving normally? | Routine / priority / urgent mix, safety-override rate |
| Do doctors agree? | Clinician override rate (simulated in this course) |
| Is it still fair? | Override rate and accuracy by Fitzpatrick skin type |
| Is anyone waiting too long? | Queue depth per tier, age of oldest case |

Significant drift, a rising override rate, or a fairness gap triggers retraining on the newest data plus logged corrections, followed by the gated model release above.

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

The optional LLM intake assistant is built only if the core system finishes early. Its scope is limited to asking the four questions and producing a patient-confirmed summary; it never interprets the lesion or affects the score.

---

## Privacy, Licensing & Regulation

- All data is public and de-identified by the original publishers; no real patient data is collected.
- Demo "patients" use public images with made-up or PAD-UFES-20 answers.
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
