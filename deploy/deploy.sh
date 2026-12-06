#!/usr/bin/env bash
# Deploy one serving image to Cloud Run without risking the live site. Used by model-pipeline-cd
# (job "deploy") and by hand:
#
#   FIREBASE_API_KEY=... deploy/deploy.sh us-central1-docker.pkg.dev/<project>/skinsort/skinsort-serving:v22
#
# 1. the image becomes a new revision with NO traffic (tag "candidate"); every setting in
#    deploy/config.env is applied too, so the service's configuration lives in Git
# 2. smoke test of the new revision (python -m src.serving.smoke): model loads and scores a photo,
#    pages load, sign-in rules hold. If it fails, visitors never see it.
# 3. all traffic moves to it, then the public address is checked; if that fails, traffic goes
#    back to the previous revision.
# Needs: gcloud logged in, Python with Pillow (PYTHON=.venv-model/bin/python locally).
set -euo pipefail
cd "$(dirname "$0")/.."
source deploy/config.env

IMAGE=${1:?usage: deploy/deploy.sh IMAGE}
: "${FIREBASE_API_KEY:?set FIREBASE_API_KEY (the Firebase web API key; public, also served at /auth-config.js)}"
PYTHON=${PYTHON:-python3}
run() { gcloud run "$@" --project "$PROJECT_ID" --region "$REGION"; }
traffic() {   # $1 = python expression on t (one traffic entry), prints the first match
  run services describe "$SERVICE" --format=json |
    "$PYTHON" -c "import json, sys; print(next(($1) for t in json.load(sys.stdin)['status']['traffic'] if ($2)))"
}

if ! run services describe "$SERVICE" --format='value(metadata.name)' >/dev/null 2>&1; then
  echo "::error::Cloud Run service $SERVICE does not exist in $PROJECT_ID/$REGION; run deploy/setup_gcp.sh first"
  exit 1
fi

PREVIOUS=$(traffic "t['revisionName']" "t.get('percent') == 100")
echo "serving now: $PREVIOUS"
run deploy "$SERVICE" --image "$IMAGE" --no-traffic --tag candidate --quiet \
  --service-account "$RUNTIME_SA" --cpu "$CPU" --memory "$MEMORY" --cpu-boost \
  --min-instances "$MIN_INSTANCES" --max-instances "$MAX_INSTANCES" \
  --concurrency "$CONCURRENCY" --timeout "$REQUEST_TIMEOUT" --port 8080 --labels app=skinsort \
  --set-env-vars "CASE_STORE=firestore,PHOTO_BUCKET=$PHOTO_BUCKET,PUSH=fcm,FIREBASE_PROJECT_ID=$PROJECT_ID,FIREBASE_API_KEY=$FIREBASE_API_KEY,COOKIE_SECURE=1"
CANDIDATE_URL=$(traffic "t['url']" "t.get('tag') == 'candidate'")
echo "new revision (no traffic yet): $CANDIDATE_URL"

echo "--- smoke test of the new revision"
if ! "$PYTHON" -m src.serving.smoke "$CANDIDATE_URL"; then
  echo "::error::the new revision failed its smoke test; visitors stay on $PREVIOUS"
  exit 1
fi

echo "--- moving all traffic to the new revision"
run services update-traffic "$SERVICE" --to-latest --quiet
if ! "$PYTHON" -m src.serving.smoke "$SITE_URL" --wait 120; then
  echo "::error::$SITE_URL failed after the switch; rolling back to $PREVIOUS"
  run services update-traffic "$SERVICE" --to-revisions "$PREVIOUS=100" --quiet
  exit 1
fi
echo "live: $IMAGE at $SITE_URL"
