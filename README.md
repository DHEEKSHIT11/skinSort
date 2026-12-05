# SkinSort

SkinSort is a two-stage dermatology appointment decision-support product:

1. The image/fusion model estimates calibrated probabilities for `routine`,
   `priority`, and `urgent`.
2. The queue policy combines those probabilities with waiting time,
   appointment-window constraints, and explicit clinician overrides.

The service never makes a diagnosis. Its output is a transparent triage aid
that requires clinician review. Urgent safety overrides are surfaced directly
and are never hidden by waiting-time or appointment-window scores.

## Expo demo

From the repository root, install the model dependencies in Python 3.11:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-model.txt
python -m pip install -r Streamlit_Labs/requirements.txt
```

Start the API in one terminal:

```bash
source .venv/bin/activate
uvicorn src.serving.api:app --host 127.0.0.1 --port 8000
```

Confirm the model is loaded:

```bash
curl http://127.0.0.1:8000/healthz
curl http://127.0.0.1:8000/readyz
```

Start the demo dashboard in a second terminal:

```bash
source .venv/bin/activate
streamlit run Streamlit_Labs/src/Dashboard.py
```

The dashboard accepts a skin image, intake answers, and an optional
appointment window. It displays severity probabilities, the applied safety
threshold, queue score contributions, eligibility, and the clinician-review
recommendation.

## API contract

`POST /v1/triage` is a multipart request with an `image`, `case_id`, and
`submitted_at`. The six `q_*` answers are optional binary values. `age`, `sex`,
`earliest_at`, `latest_at`, and `now` are optional ISO-8601 fields.

`POST /v1/queue/rank` accepts already-scored cases. This allows a deployment to
keep image storage separate from queue operations while preserving the same
ranking policy.

The API validates image type, image size, image dimensions, timestamps, case
IDs, and probability ranges. Uploaded images are deleted after inference.

## Release checks

```bash
python -m pytest -q tests
python -m pytest -q Data-Pipeline/tests
python -m scripts.score_phone_queue /absolute/path/to/cases.json \
  --model-dir artifacts/phone_fusion
```

For a container deployment:

```bash
docker build -t skinsort:expo .
docker run --rm -p 8000:8080 skinsort:expo
```

The training image is kept separately in `Dockerfile.train`; the default
`Dockerfile` is intentionally a serving image so a deployment starts the API,
not a training job.

The rubric-aligned recording sequence is in `docs/video-demo-script.md`.

## Current model evidence

The checked-in report covers 26,200 usable source images and 25,300 images
after deduplication across HAM10000, ISIC, PAD-UFES-20, and Fitzpatrick17k.
The current phone deployment report records urgent recall `0.857` and a
post-mitigation skin-tone recall gap of `0.043`. The image-model report records
urgent recall `0.873` and urgent AUC `0.934`.

These are evaluation results, not clinical validation. A clinical launch still
requires site-specific validation, clinician sign-off, privacy review, and a
monitoring/rollback process.
