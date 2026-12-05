# Expo deployment video script

Target length: 5-10 minutes. Record this on a clean terminal or fresh VM.

1. Show the repository and state that deployment is Google Cloud Run with a
   FastAPI serving container and a Streamlit client.
2. Create a Python 3.11 environment and run the two pip install commands from
   the root README.
3. Run `python -m pytest -q tests` and show all tests passing.
4. Run `docker compose config --quiet`, then run `docker compose up --build`.
5. In a second terminal, call `/healthz`, `/readyz`, and `/metrics`.
6. Send one multipart `POST /v1/triage` request with a de-identified image and
   show the severity probabilities, applied threshold, safety override, wait
   component, and recommendation.
7. Open the Streamlit dashboard, upload the same demo image, and show the
   clinician-review summary and queue explanation.
8. Show `scripts/deploy_cloud_run.sh`, the deploy workflow, and the Cloud Run
   service URL after deployment.
9. Show `scripts/monitor_model.py`, run it against a small de-identified
   monitoring window, and show the JSON report. Explain that a drift or recall
   trigger starts the retraining workflow, while release gates block a weaker
   replacement.
10. End by showing `docs/deployment.md`, the model version in `/readyz`, and the
    no-diagnosis/clinician-review safety statement.
