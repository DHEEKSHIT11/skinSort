# Monitoring and the local stack

The root `docker-compose.yml` runs the whole service on one machine: the triage API, Prometheus
(metrics and alert rules) and Grafana (dashboard). The model trainer from `docker/Dockerfile` is
there too, but it only starts when you ask for it.

The cloud deployment is monitored with Google Cloud Monitoring instead. See `docs/deployment.md`.

## What runs

| Service | URL | What it is |
|---|---|---|
| `api` | http://localhost:8080 | FastAPI triage service (`docker/Dockerfile`, target `serving_base`), with the model mounted read-only from `./models/triage_model` |
| | http://localhost:8080/review | Dermatologist review page (local login `doctor` / `demo-pass`) |
| | http://localhost:8080/health, `/metrics` | Health check and Prometheus metrics (`docs/queue_metrics.md`) |
| `prometheus` | http://localhost:9090 | Scrapes the API every 15 s and evaluates the alert rules (http://localhost:9090/alerts) |
| `grafana` | http://localhost:3000 | Dashboard "SkinSort triage service". Anyone can view it without logging in; the admin login is `admin` / `skinsort` |
| `blackbox` | (internal) | Checks whether `/health` reports the model as loaded |
| `queue-init` | (runs once) | Gives the queue volume to the API's non-root user, then exits |

Data is kept in two named volumes. `skinsort_queue` holds the SQLite review queue and the case
photos. `skinsort_prometheus-data` holds the metric history (kept for 15 days).

## Run it

You need Docker with Compose v2. On a Mac without Docker Desktop, run `colima start` first.

**1. Get the model.** The API reads the exported Production model from `models/triage_model/`. This
folder is gitignored, so you have to create it. There are two ways:

```bash
# a) Export it from the local MLflow registry. This needs mlflow.db and mlruns/ from a training run,
#    or from the backup in gs://skinsort-data-asdr/mlflow/
python -m src.training.registry export

# b) Download the deployed version from GCS (latest.json names it)
V=$(gcloud storage cat gs://skinsort-data-asdr/models/skinsort-triage/latest.json \
    | python3 -c "import json, sys; print(json.load(sys.stdin)['gcs_version'])")
mkdir -p models/triage_model
gcloud storage cp -r "gs://skinsort-data-asdr/models/skinsort-triage/v$V/*" models/triage_model/
```

Without a model, the stack still starts. Cases are then saved by the fallback, and the
`SkinSortModelNotLoaded` alert fires.

**2. Optional settings.** Put them in a `.env` file next to `docker-compose.yml`. The file is
gitignored.

```bash
DOCTOR_USER=doctor              # local login for /review (default doctor / demo-pass)
DOCTOR_PASSWORD=demo-pass
GRAFANA_ADMIN_PASSWORD=skinsort
FIREBASE_PROJECT_ID=            # optional: turns on patient sign-in, so POST /cases works
FIREBASE_API_KEY=
```

**3. Start, check, stop.**

```bash
docker compose up -d --build    # first build downloads CPU PyTorch, about 10 minutes
docker compose ps               # api should be "healthy"
curl localhost:8080/health      # {"status":"ok","model_loaded":true,...}
docker compose logs -f api
docker compose down             # stop; `docker compose down -v` also deletes the queue and metric history
```

After you edit the alert rules or `prometheus.yml`, run `curl -X POST localhost:9090/-/reload`.
Grafana reloads the dashboard JSON on its own within 30 s.

## Making the numbers move

A real case comes in through `POST /cases`. That endpoint needs a signed-in patient (Firebase). If
Firebase is not set up, it answers `401 sign in required` with no token, or `503 sign-in is not set
up` with one. `POST /triage` works without an account, but it only scores a photo and does not save
a case.

For a local demo, you can put a few made-up cases straight into the local queue:

```bash
docker compose exec -T api python - < monitoring/demo_cases.py
```

The script adds five cases from 0.1 to 3 days old. One of them is saved by the fallback, so
`SkinSortFallbackScoring` fires for 15 minutes. Then open http://localhost:8080/review and decide a
few cases. That moves the decision count and the override rate. You can also decide a case with
curl:

```bash
curl -c /tmp/skinsort.cookies -d username=doctor -d password=demo-pass localhost:8080/login
curl -b /tmp/skinsort.cookies -H 'Content-Type: application/json' \
     -d '{"final_tier": "routine"}' localhost:8080/cases/<case_id>/decision
```

## Alerts

The rules are in `prometheus/alert_rules.yml`, and each threshold is explained in a comment there.
There is no Alertmanager locally. Firing alerts show at http://localhost:9090/alerts and in the
dashboard's "Firing alerts" panel.

| Alert | Fires when | What it means | What to do |
|---|---|---|---|
| `SkinSortApiDown` (critical) | `up{job="skinsort-api"} == 0` for 1 min | Prometheus cannot reach the API. Patients cannot send cases and doctors cannot see the queue. | `docker compose ps`, `docker compose logs api` |
| `SkinSortModelNotLoaded` (critical) | The `/health` probe does not show `"model_loaded": true` for 5 min while the API is up | The API runs without its model. New cases get tier "priority" and are seen in arrival order, so urgent cases are not moved forward. | Check that `models/triage_model/MLmodel` exists (see step 1), then `docker compose restart api` |
| `SkinSortFallbackScoring` (warning) | Any case scored by the fallback in the last 15 min | A real patient's case was saved without a model score. This usually comes with the alert above. | Find out why the model failed; a dermatologist should look at those cases first |
| `SkinSortCaseWaitingTooLong` (warning) | The oldest open case has waited over 14 days, for 10 min | The clinic is falling behind. The project promises that nobody waits over 30 days. In the queue simulation, a clinic that keeps up never has a case older than about 8 days (`docs/queue_simulation.md`). | Review the oldest cases first (`/queue?sort=oldest`) |
| `SkinSortHighOverrideRate` (warning) | Override rate over 60% with at least 20 decisions, for 1 h | Dermatologists change the model's tier more often than expected. Some lowering is normal, because the model flags generously on purpose (urgent precision about 0.18). Above 60%, it can be a sign of drift. | Compare with the daily model-monitoring report before retraining |

**How "model not loaded" is checked.** `/health` always answers 200, and there is no
model gauge in `/metrics`. So a Prometheus blackbox exporter fetches `/health` and passes only if
the body contains `"model_loaded": true` (`blackbox/blackbox.yml`). The result is the
`probe_success{job="skinsort-model"}` metric.

To check the rules:

```bash
docker run --rm -v "$PWD/monitoring/prometheus:/p:ro" --entrypoint promtool \
    prom/prometheus:v3.16.0 check rules /p/alert_rules.yml
```

## Dashboard

`grafana/dashboards/skinsort.json` is loaded through `grafana/provisioning/`, together with the
Prometheus datasource. It is also Grafana's home page. The dashboard has these panels:

- Status: API up, model loaded, cases received, open cases, oldest open case and override rate.
- Charts: cases received, scored by model vs fallback, open cases by tier, oldest open case
  (with the 14-day line), decisions, and override rate (with the 60% line).
- API and model up over time, and the alerts firing now.

You cannot save changes to a provisioned dashboard from the Grafana UI. To change the dashboard,
edit the JSON file.

## Training services

These services belong to profiles, so `docker compose up` does not start them. They mount the
repository folders that the Dockerfile header describes: `Data-Pipeline/data` (DVC data, read-only),
`outputs/` (backbone checkpoints in, reports out), `models/` (export target), `mlflow.db` and `mlruns/`.

```bash
docker compose --profile train run --rm --build trainer        # model pipeline (src.training.pipeline), CPU
docker compose --profile gpu run --rm --build trainer-gpu      # image backbones (src.training.train), NVIDIA GPU
TORCH_INDEX=https://download.pytorch.org/whl/cu134 docker compose --profile gpu build trainer-gpu   # other CUDA build
```

- `mlflow.db` must exist first, either from a training run or from the GCS backup. The run stops
  with "bind source path does not exist" if it is missing.
- `mlflow.db` stores absolute artifact paths, so `mlruns/` is also mounted at this repository's own
  path. Run the commands from the repository root.
- The GPU service needs the NVIDIA Container Toolkit. It defaults to the CUDA 13.2 PyTorch build
  (`cu132`), which has torch 2.15.0.

## Files

```
docker-compose.yml                        (repository root) the stack
monitoring/
  prometheus/prometheus.yml               scrape jobs: api, model probe, prometheus itself
  prometheus/alert_rules.yml              the five alerts above
  blackbox/blackbox.yml                   the "model_loaded" probe
  grafana/provisioning/datasources/       Prometheus datasource (uid "prometheus")
  grafana/provisioning/dashboards/        loads grafana/dashboards/*.json
  grafana/dashboards/skinsort.json        the dashboard
  demo_cases.py                           made-up cases for a local demo
  cloud/                                  Google Cloud Monitoring setup (see docs/deployment.md)
```
