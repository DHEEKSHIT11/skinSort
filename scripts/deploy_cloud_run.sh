#!/usr/bin/env bash
set -euo pipefail

# Deploy the already-tested serving image. Authentication is intentionally
# external: gcloud auth, workload identity, or a CI service account supplies it.
PROJECT_ID="${GCP_PROJECT_ID:?Set GCP_PROJECT_ID}"
REGION="${GCP_REGION:-us-east1}"
SERVICE="${SKINSORT_SERVICE:-skinsort-api}"
REPOSITORY="${ARTIFACT_REPOSITORY:-skinsort}"
VERSION="${SKINSORT_MODEL_VERSION:-$(git rev-parse --short HEAD 2>/dev/null || echo local)}"
IMAGE="${REGION}-docker.pkg.dev/${PROJECT_ID}/${REPOSITORY}/${SERVICE}:${VERSION}"

gcloud builds submit \
  --project "${PROJECT_ID}" \
  --tag "${IMAGE}" \
  --timeout=1800s \
  .

gcloud run deploy "${SERVICE}" \
  --project "${PROJECT_ID}" \
  --region "${REGION}" \
  --platform managed \
  --image "${IMAGE}" \
  --port 8080 \
  --cpu 2 \
  --memory 4Gi \
  --timeout 300 \
  --concurrency 1 \
  --max-instances 3 \
  --set-env-vars "SKINSORT_MODEL_VERSION=${VERSION}" \
  --no-allow-unauthenticated

gcloud run services describe "${SERVICE}" \
  --project "${PROJECT_ID}" \
  --region "${REGION}" \
  --format='value(status.url)'
