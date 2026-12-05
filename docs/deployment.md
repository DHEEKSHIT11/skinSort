# Deployment and operations

## Selected strategy

SkinSort uses cloud deployment on Google Cloud Run. Cloud Run is appropriate
for the expo and for a small clinic deployment because the API is packaged as
a container, scales to zero, exposes a stable HTTPS endpoint, and sends
stdout/stderr to Cloud Logging. The model is CPU-served and the container is
configured with two vCPUs, 4 GiB memory, concurrency 1, and a maximum of three
instances in the provided deployment script.

The local dashboard is an expo client. It is not the production trust boundary:
the API validates uploads and owns model loading, inference, queue policy,
request logging, readiness, and metrics.

## Fresh-environment deployment

1. Create an Artifact Registry Docker repository named `skinsort` in the
   selected region.
2. Configure GitHub Actions Workload Identity Federation and grant the CI
   service account Artifact Registry Writer, Cloud Run Admin, and Service
   Account User roles.
3. Set repository secrets `GCP_WORKLOAD_IDENTITY_PROVIDER` and
   `GCP_SERVICE_ACCOUNT`. Set repository variables `GCP_PROJECT_ID` and
   `GCP_REGION`.
4. From a fresh machine with Docker and gcloud installed, authenticate and run:

   ```bash
   gcloud auth login
   gcloud config set project "$GCP_PROJECT_ID"
   gcloud services enable run.googleapis.com cloudbuild.googleapis.com \
     artifactregistry.googleapis.com
   GCP_PROJECT_ID="$GCP_PROJECT_ID" GCP_REGION="us-east1" \
     bash scripts/deploy_cloud_run.sh
   ```

5. Verify the printed URL:

   ```bash
   curl "$SERVICE_URL/healthz"
   curl "$SERVICE_URL/readyz"
   curl "$SERVICE_URL/metrics"
   ```

   A `readyz` response with `status: ready` proves the container loaded all
   four model artifacts. A real multipart request is the final inference check.

The default GitHub Actions deployment performs the same build and deploy on
pushes to `main` that touch the model, serving code, dependencies, or Docker
image. Model version is set to the full commit SHA for rollback traceability.

## Monitoring and retraining

The API emits request IDs, status, latency, and model version without logging
images or patient answers. `/metrics` exposes request and error counters in a
Prometheus-compatible format. Cloud Run captures the structured logs in Cloud
Logging.

Prediction events can be exported as JSONL or CSV with `p_urgent`, `urgent`,
and optional `label_urgent`. Create the baseline once from a representative
development window:

```bash
python -m scripts.create_monitoring_baseline \
  monitoring/reference_predictions.jsonl configs/monitoring_baseline.json
```

Run monitoring on a new window:

```bash
python -m scripts.monitor_model monitoring/predictions.jsonl \
  --baseline configs/monitoring_baseline.json \
  --output reports/monitoring.json
```

The monitor triggers retraining when population stability index is at least
`0.20`, or when at least 50 labeled cases show urgent recall below `0.80`.
The scheduled GitHub Actions workflow then trains, runs the release gates, and
uploads the monitoring report. Deployment remains gated by the release checks;
a weak candidate does not replace the current model.

Before submission, record a 5-10 minute video from a clean machine showing:
dependency installation, `docker build`, deployment script execution, health
and readiness checks, one inference request, the dashboard, and the monitoring
trigger path with a small synthetic event file.
