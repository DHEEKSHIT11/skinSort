#!/usr/bin/env bash
# One-time setup of everything SkinSort needs in Google Cloud, Firebase and GitHub, from an empty
# project to the first automatic deploy. Safe to run again: each step checks first and keeps what exists.
#
#   gcloud auth login && gcloud auth application-default login && firebase login && gh auth login
#   PROJECT_ID=<your project> GITHUB_REPO=<owner/repo> deploy/setup_gcp.sh
#
# Needs: a GCP project with billing, the gcloud / firebase / gh command-line tools, Python 3.
# Settings: deploy/config.env. After it: add the SLACK_WEBHOOK_URL secret (optional), then merge to
# main or run model-pipeline-cd by hand; its deploy job puts the real image on the service created here.
set -euo pipefail
cd "$(dirname "$0")/.."
source deploy/config.env

: "${PROJECT_ID:?set PROJECT_ID}"
PROJECT_NUMBER=$(gcloud projects describe "$PROJECT_ID" --format='value(projectNumber)')
say() { printf '\n== %s\n' "$*"; }
have() { "$@" >/dev/null 2>&1; }
token() { gcloud auth print-access-token; }
grant_project() { gcloud projects add-iam-policy-binding "$PROJECT_ID" --member "serviceAccount:$1" --role "$2" --condition=None --format=none; echo "  $2 -> ${1%%@*}"; }

say "1. APIs"
gcloud services enable --project "$PROJECT_ID" run.googleapis.com artifactregistry.googleapis.com \
  firestore.googleapis.com iam.googleapis.com iamcredentials.googleapis.com sts.googleapis.com \
  storage.googleapis.com monitoring.googleapis.com logging.googleapis.com firebase.googleapis.com \
  firebasehosting.googleapis.com identitytoolkit.googleapis.com fcm.googleapis.com firebaserules.googleapis.com
echo "  enabled"

say "2. Artifact Registry: images ($DOCKER_REPO) and model packages ($MODEL_REPO)"
for pair in "$DOCKER_REPO:docker" "$MODEL_REPO:generic"; do
  repo=${pair%%:*}; format=${pair##*:}
  if have gcloud artifacts repositories describe "$repo" --project "$PROJECT_ID" --location "$REGION"; then echo "  exists: $repo"
  else gcloud artifacts repositories create "$repo" --project "$PROJECT_ID" --location "$REGION" --repository-format "$format"; fi
done

say "3. Buckets: data + model registry ($DATA_BUCKET), private case photos ($PHOTO_BUCKET)"
for bucket in "$DATA_BUCKET" "$PHOTO_BUCKET"; do
  if have gcloud storage buckets describe "gs://$bucket"; then echo "  exists: gs://$bucket"
  else gcloud storage buckets create "gs://$bucket" --project "$PROJECT_ID" --location "$REGION" \
         --uniform-bucket-level-access --public-access-prevention; fi
done

say "4. Firestore (cases, decisions, accounts) with rules that deny all direct access"
if have gcloud firestore databases describe --database='(default)' --project "$PROJECT_ID"; then echo "  exists: (default)"
else gcloud firestore databases create --project "$PROJECT_ID" --location "$REGION" --type firestore-native; fi

say "5. Service accounts"
for sa in "$RUNTIME_SA:SkinSort serving (Cloud Run)" "$PIPELINE_SA:SkinSort pipeline (GitHub Actions, Airflow)"; do
  email=${sa%%:*}; name=${sa#*:}
  if have gcloud iam service-accounts describe "$email" --project "$PROJECT_ID"; then echo "  exists: $email"
  else gcloud iam service-accounts create "${email%%@*}" --project "$PROJECT_ID" --display-name "$name"; fi
done

say "6. Permissions (least privilege)"
grant_project "$RUNTIME_SA" roles/datastore.user
grant_project "$RUNTIME_SA" roles/firebasecloudmessaging.admin
gcloud storage buckets add-iam-policy-binding "gs://$PHOTO_BUCKET" --member "serviceAccount:$RUNTIME_SA" --role roles/storage.objectUser --format=none
echo "  roles/storage.objectUser on gs://$PHOTO_BUCKET -> ${RUNTIME_SA%%@*}"
gcloud storage buckets add-iam-policy-binding "gs://$DATA_BUCKET" --member "serviceAccount:$PIPELINE_SA" --role roles/storage.objectAdmin --format=none
echo "  roles/storage.objectAdmin on gs://$DATA_BUCKET -> ${PIPELINE_SA%%@*}"
for repo in "$DOCKER_REPO" "$MODEL_REPO"; do
  gcloud artifacts repositories add-iam-policy-binding "$repo" --project "$PROJECT_ID" --location "$REGION" \
    --member "serviceAccount:$PIPELINE_SA" --role roles/artifactregistry.writer --format=none
  echo "  roles/artifactregistry.writer on $repo -> ${PIPELINE_SA%%@*}"
done
grant_project "$PIPELINE_SA" roles/run.developer             # deploy new revisions
grant_project "$PIPELINE_SA" roles/datastore.viewer          # daily model check reads cases and decisions
grant_project "$PIPELINE_SA" roles/monitoring.metricWriter   # ... and writes its numbers
gcloud iam service-accounts add-iam-policy-binding "$RUNTIME_SA" --project "$PROJECT_ID" \
  --member "serviceAccount:$PIPELINE_SA" --role roles/iam.serviceAccountUser --format=none
echo "  roles/iam.serviceAccountUser on ${RUNTIME_SA%%@*} -> ${PIPELINE_SA%%@*} (deploys run as the serving account)"

say "7. Keyless login for GitHub Actions (Workload Identity Federation, only $GITHUB_REPO)"
if have gcloud iam workload-identity-pools describe "$WIF_POOL" --project "$PROJECT_ID" --location global; then echo "  exists: pool $WIF_POOL"
else gcloud iam workload-identity-pools create "$WIF_POOL" --project "$PROJECT_ID" --location global --display-name "GitHub Actions"; fi
if have gcloud iam workload-identity-pools providers describe "$WIF_PROVIDER" --project "$PROJECT_ID" --location global --workload-identity-pool "$WIF_POOL"; then
  echo "  exists: provider $WIF_PROVIDER"
else
  gcloud iam workload-identity-pools providers create-oidc "$WIF_PROVIDER" --project "$PROJECT_ID" --location global \
    --workload-identity-pool "$WIF_POOL" --issuer-uri https://token.actions.githubusercontent.com \
    --attribute-mapping "google.subject=assertion.sub,attribute.repository=assertion.repository" \
    --attribute-condition "assertion.repository=='$GITHUB_REPO'"
fi
gcloud iam service-accounts add-iam-policy-binding "$PIPELINE_SA" --project "$PROJECT_ID" --role roles/iam.workloadIdentityUser \
  --member "principalSet://iam.googleapis.com/projects/$PROJECT_NUMBER/locations/global/workloadIdentityPools/$WIF_POOL/attribute.repository/$GITHUB_REPO" --format=none
echo "  only $GITHUB_REPO may act as ${PIPELINE_SA%%@*}"

say "8. Firebase: project, web app (API key), email/password sign-in, Firestore rules"
if firebase projects:list --json | python3 -c "import json, sys; sys.exit(0 if any(p['projectId'] == sys.argv[1] for p in json.load(sys.stdin)['result']) else 1)" "$PROJECT_ID"; then
  echo "  exists: Firebase project $PROJECT_ID"
else
  firebase projects:addfirebase "$PROJECT_ID"
fi
if [ -z "${FIREBASE_API_KEY:-}" ]; then
  APP_ID=$(firebase apps:list WEB --project "$PROJECT_ID" --json | python3 -c "import json, sys; r = json.load(sys.stdin)['result']; print(r[0]['appId'] if r else '')")
  [ -n "$APP_ID" ] || APP_ID=$(firebase apps:create WEB skinsort-web --project "$PROJECT_ID" --json | python3 -c "import json, sys; print(json.load(sys.stdin)['result']['appId'])")
  FIREBASE_API_KEY=$(firebase apps:sdkconfig WEB "$APP_ID" --project "$PROJECT_ID" --json | python3 -c "import json, sys; print(json.load(sys.stdin)['result']['sdkConfig']['apiKey'])")
fi
echo "  web API key found (public by design)"
CONFIG_URL="https://identitytoolkit.googleapis.com/admin/v2/projects/$PROJECT_ID/config"
if curl -sf -H "Authorization: Bearer $(token)" -H "x-goog-user-project: $PROJECT_ID" "$CONFIG_URL" |
     python3 -c "import json, sys; sys.exit(0 if json.load(sys.stdin).get('signIn', {}).get('email', {}).get('enabled') else 1)"; then
  echo "  email/password sign-in: on"
else
  curl -sf -X PATCH -H "Authorization: Bearer $(token)" -H "x-goog-user-project: $PROJECT_ID" -H "Content-Type: application/json" \
    "$CONFIG_URL?updateMask=signIn.email.enabled,signIn.email.passwordRequired" \
    -d '{"signIn": {"email": {"enabled": true, "passwordRequired": true}}}' >/dev/null
  echo "  email/password sign-in: turned on"
fi
firebase deploy --only firestore:rules --project "$PROJECT_ID" --non-interactive | tail -1

say "9. Cloud Run service $SERVICE (public; a placeholder image until the first pipeline deploy)"
if have gcloud run services describe "$SERVICE" --project "$PROJECT_ID" --region "$REGION"; then
  echo "  exists: $(gcloud run services describe "$SERVICE" --project "$PROJECT_ID" --region "$REGION" --format='value(status.url)')"
else
  gcloud run deploy "$SERVICE" --project "$PROJECT_ID" --region "$REGION" --image us-docker.pkg.dev/cloudrun/container/hello \
    --service-account "$RUNTIME_SA" --allow-unauthenticated --max-instances "$MAX_INSTANCES" --labels app=skinsort --quiet
fi

say "10. Public address https://$HOSTING_SITE.web.app (Firebase Hosting -> Cloud Run, firebase.json)"
if firebase hosting:sites:get "$HOSTING_SITE" --project "$PROJECT_ID" >/dev/null 2>&1; then echo "  exists: $HOSTING_SITE"
else firebase hosting:sites:create "$HOSTING_SITE" --project "$PROJECT_ID" --non-interactive; fi
firebase deploy --only hosting --project "$PROJECT_ID" --non-interactive | tail -1

say "11. GitHub $GITHUB_REPO: secrets, deploy environment, protected main"
PROVIDER_NAME="projects/$PROJECT_NUMBER/locations/global/workloadIdentityPools/$WIF_POOL/providers/$WIF_PROVIDER"
existing=$(gh secret list --repo "$GITHUB_REPO" --json name --jq '.[].name')
for pair in "GCP_PROJECT_ID=$PROJECT_ID" "GCP_SERVICE_ACCOUNT=$PIPELINE_SA" \
            "GCP_WORKLOAD_IDENTITY_PROVIDER=$PROVIDER_NAME" "FIREBASE_API_KEY=$FIREBASE_API_KEY"; do
  name=${pair%%=*}
  if grep -qx "$name" <<< "$existing"; then echo "  exists: secret $name"
  else gh secret set "$name" --repo "$GITHUB_REPO" --body "${pair#*=}"; echo "  set: secret $name"; fi
done
grep -qx SLACK_WEBHOOK_URL <<< "$existing" || echo "  (optional) add SLACK_WEBHOOK_URL for Slack alerts: gh secret set SLACK_WEBHOOK_URL --repo $GITHUB_REPO"
if gh api "repos/$GITHUB_REPO/environments/production" >/dev/null 2>&1; then
  echo "  exists: environment production (approval on/off: deploy/approval.sh)"
else
  echo '{"deployment_branch_policy": {"protected_branches": true, "custom_branch_policies": false}}' |
    gh api -X PUT "repos/$GITHUB_REPO/environments/production" --input - >/dev/null
  echo "  created: environment production (deploys from protected branches only, no approval; add one with deploy/approval.sh on)"
fi
echo '{"required_status_checks": {"strict": false, "checks": [{"context": "model tests", "app_id": 15368}, {"context": "data pipeline tests", "app_id": 15368}]},
       "enforce_admins": false, "required_pull_request_reviews": {"required_approving_review_count": 0},
       "restrictions": null, "allow_force_pushes": false, "allow_deletions": false}' |
  gh api -X PUT "repos/$GITHUB_REPO/branches/main/protection" --input - >/dev/null
echo "  main: pull requests only, 'model tests' and 'data pipeline tests' must pass"

say "12. Monitoring: uptime check, alert policies, dashboard"
PROJECT_ID=$PROJECT_ID SERVICE=$SERVICE SITE_HOST="$HOSTING_SITE.web.app" deploy/setup_monitoring.sh

cat <<EOF

Setup complete.
  Next: merge a change to main (or: gh workflow run model-pipeline-cd.yml --repo $GITHUB_REPO).
  The pipeline trains, checks and builds the image, then deploys it (deploy/deploy.sh) to:
    $SITE_URL
  Daily drift/decay check: .github/workflows/model-monitoring.yml (or run it by hand in Actions).
EOF
