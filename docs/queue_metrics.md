# Health and metrics

Two endpoints let a monitor (Prometheus and Grafana locally, the Cloud Monitoring uptime check in
the cloud) watch the service without looking at any patient data. Neither returns a case id,
photo, answer or score.

## GET /health

Answers 200 whenever the app is running, even if the model is missing:

    {"status": "ok", "model_loaded": false, "model": {}}

`model_loaded` is true once the model has loaded (and `model` then holds its version info).
When it is false, new cases are still accepted and saved by the fallback.
Use `/health` for "is the service up?" and `model_loaded` for "is the model there?".

## GET /metrics

Plain text in the Prometheus format. Counters only go up; gauges go up and down.

| Metric | Type | What it tells you |
|---|---|---|
| `skinsort_cases_received_total` | counter | Every case ever received. |
| `skinsort_cases_scored_total{scorer="model"}` | counter | Cases the model scored. |
| `skinsort_cases_scored_total{scorer="fallback"}` | counter | Cases saved while the model was down (tier priority, first come first served). A rising share means the model is failing. |
| `skinsort_queue_open_cases{tier=...}` | gauge | Cases waiting for a dermatologist, per tier. |
| `skinsort_queue_oldest_open_days` | gauge | How long the longest-waiting open case has waited. A growing value means the clinic is falling behind or someone is being forgotten. |
| `skinsort_decisions_total` | counter | Decisions dermatologists have recorded. |
| `skinsort_override_rate` | gauge | Share of decisions that changed the model's tier. Left out until the first decision. A rising rate means the model and the doctors disagree more: a sign it may need retraining. |

All numbers are read from the case store when `/metrics` is requested, so they are
always current.

## Limits

- The numbers are counted from the case store: Firestore in the cloud (kept across restarts and
  deploys), a SQLite file locally (`QUEUE_DB`). If the local file is lost, for example with
  `docker compose down -v`, the counters start again from zero.
- The override rate is not a measure of accuracy: a doctor may change a tier for reasons
  other than a model error.
- No alert thresholds are set here. The local Prometheus alerts are in
  `monitoring/prometheus/alert_rules.yml` (`monitoring/README.md`). In the cloud nothing scrapes
  `/metrics`: Cloud Monitoring uses Cloud Run's own request metrics, the uptime check on `/health` and the
  numbers of the daily model check (`docs/deployment.md`, sections 6 and 7).

## Trying it

    curl localhost:8080/health
    curl localhost:8080/metrics
