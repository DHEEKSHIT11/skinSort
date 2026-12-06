#!/usr/bin/env bash
# Google Cloud Monitoring for the live service: an uptime check on the public site, alert policies
# (site down, server errors, slow responses, model needs retraining) e-mailed to ALERT_EMAIL, and the
# "SkinSort" dashboard. Definitions live in monitoring/cloud/. Safe to run again: existing items are kept.
#
#   PROJECT_ID=skinsort-512623 ALERT_EMAIL=you@example.com deploy/setup_monitoring.sh
set -euo pipefail

PROJECT_ID=${PROJECT_ID:-$(gcloud config get-value project 2>/dev/null)}
SERVICE=${SERVICE:-skinsort}
SITE_HOST=${SITE_HOST:-skinsortapp.web.app}
ALERT_EMAIL=${ALERT_EMAIL:-$(gcloud config get-value account 2>/dev/null)}
CLOUD_DIR="$(cd "$(dirname "$0")/.." && pwd)/monitoring/cloud"
API="https://monitoring.googleapis.com/v3/projects/$PROJECT_ID"
TMP=$(mktemp -d); trap 'rm -rf "$TMP"' EXIT

say() { printf '\n== %s\n' "$*"; }
api() { curl -sf -H "Authorization: Bearer $(gcloud auth print-access-token)" -H "Content-Type: application/json" "$@"; }
render() {
  sed -e "s|__PROJECT_ID__|$PROJECT_ID|g" -e "s|__SERVICE__|$SERVICE|g" \
      -e "s|__CHECK_ID__|${CHECK_ID:-}|g" -e "s|__CHANNEL__|${CHANNEL:-}|g" "$1" > "$2"
}

say "Uptime check: https://$SITE_HOST/health must say the model is loaded"
CHECK=$(gcloud monitoring uptime list-configs --project "$PROJECT_ID" \
          --filter='displayName="SkinSort site"' --format='value(name)' 2>/dev/null | head -1)
if [ -z "$CHECK" ]; then
  gcloud monitoring uptime create "SkinSort site" --project "$PROJECT_ID" \
    --resource-type=uptime-url --resource-labels="host=$SITE_HOST,project_id=$PROJECT_ID" \
    --protocol=https --path=/health --period=5 --timeout=30 \
    --matcher-type=contains-string --matcher-content='"model_loaded":true'
  CHECK=$(gcloud monitoring uptime list-configs --project "$PROJECT_ID" \
            --filter='displayName="SkinSort site"' --format='value(name)' | head -1)
else
  echo "exists: $CHECK"
fi
CHECK_ID=${CHECK##*/}

say "E-mail channel for alerts: $ALERT_EMAIL"
CHANNEL=$(api "$API/notificationChannels" | python3 -c "
import json, sys
for c in json.load(sys.stdin).get('notificationChannels', []):
    if c.get('type') == 'email' and c.get('labels', {}).get('email_address') == sys.argv[1]:
        print(c['name']); break" "$ALERT_EMAIL")
if [ -z "$CHANNEL" ]; then
  CHANNEL=$(api -X POST "$API/notificationChannels" \
    -d "{\"type\": \"email\", \"displayName\": \"SkinSort alerts\", \"labels\": {\"email_address\": \"$ALERT_EMAIL\"}}" |
    python3 -c "import json, sys; print(json.load(sys.stdin)['name'])")
  echo "created: $CHANNEL"
else
  echo "exists: $CHANNEL"
fi

say "Alert policies"
for file in "$CLOUD_DIR"/alerts/*.json; do
  name=$(python3 -c "import json, sys; print(json.load(open(sys.argv[1]))['displayName'])" "$file")
  if [ -n "$(gcloud monitoring policies list --project "$PROJECT_ID" --filter="displayName=\"$name\"" --format='value(name)')" ]; then
    echo "exists: $name"
  else
    render "$file" "$TMP/policy.json"
    gcloud monitoring policies create --project "$PROJECT_ID" --policy-from-file="$TMP/policy.json" --format='value(name)' >/dev/null
    echo "created: $name"
  fi
done

say "Dashboard (kept in step with monitoring/cloud/dashboard.json)"
render "$CLOUD_DIR/dashboard.json" "$TMP/dashboard.json"
DASH=$(gcloud monitoring dashboards list --project "$PROJECT_ID" --filter='displayName="SkinSort"' --format='value(name)' | head -1)
if [ -n "$DASH" ]; then
  ETAG=$(gcloud monitoring dashboards describe "${DASH##*/}" --project "$PROJECT_ID" --format='value(etag)')
  python3 -c "import json, sys; d = json.load(open(sys.argv[1])); d['etag'] = sys.argv[2]; json.dump(d, open(sys.argv[1], 'w'))" \
    "$TMP/dashboard.json" "$ETAG"
  gcloud monitoring dashboards update "${DASH##*/}" --project "$PROJECT_ID" --config-from-file="$TMP/dashboard.json" --format='value(name)' >/dev/null
  echo "updated: SkinSort"
else
  gcloud monitoring dashboards create --project "$PROJECT_ID" --config-from-file="$TMP/dashboard.json" --format='value(name)' >/dev/null
  echo "created: SkinSort"
fi

echo
echo "Done. Dashboard: https://console.cloud.google.com/monitoring/dashboards?project=$PROJECT_ID"
echo "Uptime:    https://console.cloud.google.com/monitoring/uptime?project=$PROJECT_ID"
