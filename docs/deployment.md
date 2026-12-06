# Deploying SkinSort

SkinSort is deployed to the **cloud** on **Google Cloud Platform**, with **Cloud Run** as the
service: one container holds the FastAPI API, the web pages and the triage model. Around it:

| Piece | Service | What it does |
|---|---|---|
| Public address | Firebase Hosting, https://skinsortapp.web.app | Forwards every request to Cloud Run (`firebase.json`) |
| API + model | Cloud Run service `skinsort` (us-central1) | Serves `/triage`, the patient and doctor pages, the review queue |
| Images and models | Artifact Registry (`skinsort`, `skinsort-models`), GCS `gs://skinsort-data-asdr/models/` | Versioned serving images (`skinsort-serving:vN`) and model registry |
| Data | Firestore, GCS `gs://<project>-case-photos` (private) | Cases, decisions, accounts; case photos |
| Sign-in | Firebase Authentication | Patients and dermatologists (role in the token) |
| CI/CD | GitHub Actions + Workload Identity Federation (no keys) | Test, train, gate, build, deploy, monitor |
| Monitoring | Cloud Monitoring + Cloud Logging, Slack, e-mail | Uptime, errors, latency, data drift, model decay |

```mermaid
flowchart LR
    Dev[git push / merge to main] --> CI[model tests + data pipeline tests]
    CI --> CD[model-pipeline-cd: CI gate → DVC data → train → validate → bias → select → registry gate → compare with deployed → push model + image]
    CD --> AP{approval on?}
    AP -->|approved / off| DEP[deploy/deploy.sh: revision without traffic → smoke test → switch → public check / rollback]
    DEP --> RUN[Cloud Run skinsort] --> WEB[skinsortapp.web.app]
    MON[model-monitoring, daily: drift + decay] -->|threshold crossed| CD
    RUN --> CM[Cloud Monitoring: uptime, 5xx, latency, dashboard] --> Mail[e-mail]
    CD --> Slack[Slack #pipeline-alerts]
    MON --> Slack
```

Every deploy step is a script in the repository; nothing is clicked in a console.

| File | Purpose |
|---|---|
| `deploy/config.env` | All cloud settings (project, region, service size, buckets, site name) |
| `deploy/setup_gcp.sh` | One-time setup of Google Cloud, Firebase and GitHub (safe to run again) |
| `deploy/deploy.sh` | Deploy one image safely (used by the pipeline and by hand) |
| `deploy/setup_monitoring.sh` | Uptime check, alert policies and dashboard (`monitoring/cloud/`) |
| `deploy/approval.sh` | Turn the human approval before deploys on or off |
| `.github/workflows/model-pipeline-cd.yml` | Retrain → validate → registry → image → deploy |
| `.github/workflows/model-monitoring.yml` | Daily drift and decay check; triggers retraining |
| `src/serving/smoke.py` | The post-deploy test (model inference included) |
| `docker/Dockerfile`, `docker-compose.yml` | The images, and the full stack locally (`monitoring/README.md`) |

---

## 1. Prerequisites (fresh machine)

You need a Google Cloud project with billing, admin rights on the GitHub repository, and these tools:

```bash
# macOS (Homebrew)
brew install git python@3.11 gh node
brew install --cask google-cloud-sdk
npm install -g firebase-tools

# Debian / Ubuntu
sudo apt-get install -y git python3.11 python3.11-venv curl nodejs npm
curl -sSL https://sdk.cloud.google.com | bash && exec -l $SHELL
npm install -g firebase-tools
# gh: https://github.com/cli/cli/blob/trunk/docs/install_linux.md
```

Log in (each opens a browser once):

```bash
gcloud auth login
gcloud auth application-default login      # for the Python tools (admin script, monitoring)
gcloud config set project <PROJECT_ID>
firebase login
gh auth login
```

## 2. Get the code

```bash
git clone https://github.com/DHEEKSHIT11/skinSort.git && cd skinSort
python3.11 -m venv .venv-model && source .venv-model/bin/activate
pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0 torchvision==0.29.2
pip install -r requirements-dev.txt         # model + tests; enough for the smoke test and admin script
```

## 3. One-time cloud setup

```bash
PROJECT_ID=<PROJECT_ID> GITHUB_REPO=<owner>/<repo> deploy/setup_gcp.sh
```

It checks each item and creates only what is missing, so it is safe to run on a project that is
already set up: existing items are reported as `exists`, and the rest (role grants, Firestore rules,
Hosting, branch protection, the dashboard) are applied again with the same values. In order:

1. Enables the APIs (Cloud Run, Artifact Registry, Firestore, IAM, Monitoring, Firebase, ...).
2. Artifact Registry repositories `skinsort` (images) and `skinsort-models` (model packages).
3. Buckets: the data / model-registry bucket and the private case-photo bucket.
4. Firestore database; its rules deny all direct access (`firestore.rules`).
5. Service accounts `skinsort-serving` (runs the service) and `skinsort-pipeline` (GitHub Actions).
6. Least-privilege roles for both (Firestore, FCM, one bucket each, deploy rights, metric writing).
7. Workload Identity Federation: only this GitHub repository can act as the pipeline account; no key files.
8. Firebase: project, web app and its API key, email/password sign-in, Firestore rules.
9. The Cloud Run service (public), with a placeholder image until the first deploy.
10. Firebase Hosting site `skinsortapp` → https://skinsortapp.web.app.
11. GitHub: the secrets the workflows use, the `production` environment, and protection on `main`
    (pull requests only; `model tests` and `data pipeline tests` must pass; repository admins can
    bypass it).
12. Monitoring (`deploy/setup_monitoring.sh`): uptime check, four alert policies e-mailed to you, dashboard.

Optional: Slack alerts. Create an incoming webhook for your channel and run
`gh secret set SLACK_WEBHOOK_URL --repo <owner>/<repo>`.

The training pipeline also needs the versioned data (DVC remote in the data bucket, made by the data
pipeline, `Data-Pipeline/README.md`) and the GPU-trained image backbone at
`gs://<data bucket>/models/backbones/efficientnet_b3/best.pt` (`python -m src.training.train` on a GPU machine).

## 4. Deploy

**Automatically.** Every merge to `main` that changes `src/`, `tests/`, `configs/`, `deploy/`,
`docker/`, `params.yaml`, `requirements-model.txt`, `requirements-dev.txt`, `pytest.ini`, `.flake8`,
`.github/workflows/model-pipeline-*.yml` or `Data-Pipeline/dvc.lock` runs the steps below. A merge
that changes only docs, `mobile/` or `monitoring/` deploys nothing.

1. `model-pipeline-ci`: lint and unit tests.
2. `model-pipeline-cd`, job `pipeline`:
   - CI gate: stops if any CI run on the commit failed;
   - pulls the DVC data version pinned in `Data-Pipeline/dvc.lock` and the backbone;
   - trains, validates, checks bias and selects the model;
   - registry gate (validation AUC ≥ 0.75, calibration error ≤ 0.05), then a comparison with the
     deployed model: if the new validation AUC is more than 0.01 below the deployed one, nothing is
     pushed and the deployed version stays (`params.yaml`, `registry`);
   - pushes the model to GCS and Artifact Registry, and builds and pushes `skinsort-serving:vN`.
3. `model-pipeline-cd`, job `deploy` runs `deploy/deploy.sh`, which:
   - deploys the image as a new Cloud Run revision with **no traffic**;
   - smoke-tests it: the model loads and scores a photo, the pages load, sign-in rules hold;
   - moves all traffic to it;
   - checks https://skinsortapp.web.app, and goes back to the previous revision if that fails.
4. Slack reports each result. The deploy status is also in the Actions run and in the repository's
   **Deployments** (environment `production`).

**Approval.** It is off since 2026-12-06, so deploys are fully automatic. A required reviewer can be
switched on for extra safety (for example, before a demo). Then the deploy job waits for **Review
deployments → Approve** in GitHub Actions. Switch it off again for fully automatic deploys:

```bash
deploy/approval.sh          # show the current setting
deploy/approval.sh off      # fully automatic
deploy/approval.sh on       # wait for your approval
```

**By hand:**

```bash
gh workflow run model-pipeline-cd.yml          # the whole pipeline, from main
# or deploy an image that is already in Artifact Registry:
FIREBASE_API_KEY=<web api key> PYTHON=.venv-model/bin/python \
  deploy/deploy.sh us-central1-docker.pkg.dev/<PROJECT_ID>/skinsort/skinsort-serving:v22
```

## 5. Verify the deployment

```bash
URL=https://skinsortapp.web.app
curl -s $URL/health                                    # {"status":"ok","model_loaded":true,"model":{...}}
curl -s -F photo=@path/to/skin_photo.jpg -F q_itch=6 -F q_grew=yes -F age=60 -F sex=female \
     $URL/triage                                       # model inference: triage tier and probabilities
python -m src.serving.smoke $URL                       # the full post-deploy check, PASS / FAIL per line
```

In a browser:
- Patients: open https://skinsortapp.web.app, create an account, send a photo, and see it in **My cases**.
- Dermatologists: an admin first gives the account the doctor role:
  `python -m src.serving.admin make-doctor <email> --project <PROJECT_ID>`.
  Then sign in at https://skinsortapp.web.app/login and review the queue.

## 6. Logs and monitoring (the service)

- **Dashboard**: Cloud Monitoring → Dashboards → **SkinSort**. It shows requests by status, response
  time p50/p95, 5xx errors, instances, memory, the uptime check, and the model charts (section 7).
  Lines marked "(simulated)" come from demo runs.
- **Uptime check**: `/health` on the public address every 5 minutes, from several regions. It must
  report `"model_loaded":true`.
- **Alert policies** (e-mail), defined in `monitoring/cloud/alerts/`:
  - site down or model not loaded;
  - more than 5 server errors in 5 minutes;
  - p95 latency above 15 s for 10 minutes;
  - model needs retraining.
- **Logs**: Cloud Run → `skinsort` → Logs, or
  `gcloud logging read 'resource.type="cloud_run_revision" AND resource.labels.service_name="skinsort"' --limit 50`.
  The API logs every case received, every push notification and every error.
- **Pipeline logs**: each GitHub Actions run, plus Slack `#pipeline-alerts`.
- **Queue metrics**: `GET /metrics` in Prometheus format (`docs/queue_metrics.md`). Locally,
  `docker compose up` runs Prometheus and Grafana on it (`monitoring/README.md`).

## 7. Model monitoring and automatic retraining

`.github/workflows/model-monitoring.yml` runs every day at 13:00 UTC (GitHub may start scheduled
runs late), or by hand from Actions. It runs `python -m src.monitoring.check` on the live Firestore
data. Thresholds are in `configs/monitoring.yaml`.

| Check | How | Threshold |
|---|---|---|
| Data drift | PSI of each input vs the training photos (`configs/monitoring_reference.json`): photo brightness, contrast, sharpness (measured by the server on upload), age, sex, the six answers | ≥ 2 inputs with PSI > 0.25 |
| Prediction drift | Share of cases the model flags urgent vs the validation share (0.52) | shift > 0.20 |
| Model decay | Urgent recall from the dermatologists' decisions (the model's tier is stored next to theirs) | < 0.70, with ≥ 10 urgent decisions |
| Warnings only | PSI 0.10–0.25, override rate > 0.60 | Slack warning |

Only the first three rows start a retrain; there is no fairness trigger.

The urgent-share reference (0.52) is the validation share with one threshold. With the per-group
thresholds the deployed model flags about 62% of phone photos, so a normal day sits about 0.10 above
the reference, inside the 0.20 limit.

At least 30 cases (drift) or 20 decisions (decay) in the 30-day window are needed; with fewer, the
check reports `not-enough-data` and triggers nothing.

When a threshold is crossed:
1. Slack: "Retraining triggered", with the reasons.
2. `model-pipeline-cd` starts. It pulls the data, retrains, validates and compares with the
   deployed model. It deploys **only if the new model passes the same gates as any release**
   (section 4: registry gate, and a validation AUC at most 0.01 below the deployed model's);
   otherwise the current one stays.
3. The Cloud Monitoring alert "model needs retraining" e-mails you.

Cooldown (`cooldown_days`, 7): if this check started a retrain because of real drift or decay in
the last 7 days, a needed retrain only sends a Slack warning. Each run that the check starts is
titled by who started it: `model-pipeline-cd (monitoring)`, `(simulated)` or `(manual)`. Only
`(monitoring)` runs start the cooldown, so demo runs never hold back a real retrain. Simulated runs
and `force_retrain` also skip the cooldown themselves.

**What retraining learns from.** A drift- or decay-triggered retrain uses the **DVC data version
pinned in `Data-Pipeline/dvc.lock` on `main`**: the same pipeline and data as a normal run. A new data
version from the data pipeline counts once its `dvc.lock` is merged to `main`. It does **not** yet
learn from new patient cases. Feeding back dermatologist-reviewed cases, only where the patient
opted in, is designed but not built (section 10 explains why). So retraining gives a validated model
on the current data version and never deploys one that fails the gates. It cannot fix drift that
only new labelled data would fix.

Every run also writes its numbers to Cloud Monitoring (`custom.googleapis.com/skinsort/*`), so the
dashboard charts drift and decay over time. The report is attached to the Actions run.

Privacy: the check reads only answers, age, sex, the photo measurements and decisions. Photos,
names and e-mails never leave Google Cloud.

**Demonstrating the automatic trigger.** While the live queue is too small to judge, run the same
check on made-up cases instead (`src/monitoring/simulate.py`). They are sampled from the training
photos and then shifted: darker photos and different answers for drift, or the model missing
urgent cases for decay. The real decision logic then finds the problem and starts the real
retraining pipeline, which redeploys automatically.

Everything simulated is labelled as such: the report, the Slack message, and separate
`custom.googleapis.com/skinsort/simulated/*` metrics, shown as "(simulated)" lines on the
dashboard. These never fire the live alerts. `python -m src.monitoring.simulate --project <PROJECT_ID>`
writes a simulated day of history to those metrics (drift and decay growing hour by hour), so the
dashboard charts show a trend.

```bash
gh workflow run model-monitoring.yml                              # check the live queue now
gh workflow run model-monitoring.yml -f simulate=drift            # demo: simulated drift -> automatic retrain + redeploy
gh workflow run model-monitoring.yml -f simulate=decay            # demo: simulated decay (urgent recall drops)
gh workflow run model-monitoring.yml -f force_retrain=true        # start retraining regardless
CASE_STORE=firestore FIREBASE_PROJECT_ID=<PROJECT_ID> python -m src.monitoring.check   # same check locally
python -m src.monitoring.reference      # rebuild the reference after a new data version or model
```

## 8. Rollback

- **Automatic.** A revision that fails its smoke test never gets traffic. If the public check fails
  after the switch, traffic goes back to the previous revision.
- **By hand**, to any earlier revision:
  ```bash
  gcloud run revisions list --service skinsort --region us-central1
  gcloud run services update-traffic skinsort --region us-central1 --to-revisions <revision>=100
  ```
- **Registry pointer**: `python -m src.training.registry rollback-gcs --image us-central1-docker.pkg.dev/<PROJECT_ID>/skinsort/skinsort-serving`
  moves `latest.json` (the model the next pipeline run compares against) and the image's `latest`
  tag back one version. It does not change what Cloud Run serves; for the site, use the
  `update-traffic` command above.

## 9. Costs and cleanup

Cloud Run scales to zero (`MIN_INSTANCES=0`), and request-based billing charges only while
requests run. The uptime check's requests every few minutes also keep the instance warm. Firestore,
Hosting, uptime checks and alerting stay within the free tiers at this traffic.

Before a live demo, one instance kept running removes the ~35 s cold start entirely:

```bash
gcloud run services update skinsort --region us-central1 --min-instances 1   # then back to 0
```

`deploy/deploy.sh` applies `deploy/config.env` on every deploy, so this lasts only until the next
merge deploys. To keep it through a demo period, set `MIN_INSTANCES=1` in `deploy/config.env` (the
merge redeploys with it) and set it back to 0 afterwards.

To remove everything, delete the Cloud Run service, the Hosting site, the buckets and the
Artifact Registry repositories, or simply the whole project.

## 10. Privacy and compliance

SkinSort is a student project, built on public research datasets and test accounts. It is not a
medical device. This section describes what protects patient data today and what a real clinic
would still need. It is not legal advice; a real deployment needs a privacy and legal review.

**Does HIPAA apply?** Not today. HIPAA covers clinics, hospitals and insurers ("covered entities")
and the companies that handle patient data for them ("business associates"). If a clinic used
SkinSort, the team would become a business associate, and HIPAA would apply in full. Storing
patient data, even at large scale, is allowed under HIPAA. What it regulates is who may hold the
data, how it is protected and what it may be used for.

**Protected data here:**
- the skin photos;
- the answers, age and sex;
- the account e-mail and name;
- the dates cases were sent.

These sit in Firestore and in the private photo bucket.

**In place today**

| Safeguard | How |
|---|---|
| Encryption | HTTPS everywhere; Google encrypts Firestore and Cloud Storage at rest |
| Access control | Private, non-public photo bucket; Firestore rules deny all direct access; only the server's service account reads and writes case data, and the pipeline's account can only read Firestore, for the daily check; both have the narrowest roles (`deploy/setup_gcp.sh` step 6) |
| No keys to leak | No service-account key files; GitHub signs in through Workload Identity Federation |
| Least exposure | A patient sees only their own cases and never a tier or score. Only doctor accounts see the queue. Push notifications carry generic text only |
| Monitoring without photos | The daily check reads answers, age, sex, photo measurements and decisions; no photos, names or e-mails |
| Consent for training | An opt-in box per case, unticked by default and separate from care; it can be changed at any time (below) |

**Consent for training.**
- When sending a photo, the patient can tick "Optional: help improve SkinSort". This allows that
  case's photo and answers, without name or e-mail, to be used to train the model after review.
- The case is reviewed the same way either way.
- The choice is stored per case (`consent_training`). The patient can change it at any time in
  My cases, on the website or in the app (`POST /me/cases/{id}/consent`).
- Any later training export must use only cases whose current value is "yes". A model already
  trained keeps what it learned, and a real privacy notice must say so.
- For HIPAA, this would become a formal *authorization*: the data, the purpose, who uses it, an
  expiry date, the right to revoke, and an electronic signature.

**Still needed before real patients**
1. **Business associate agreement (BAA).** Google offers a BAA covering many Cloud services,
   including Cloud Run, Firestore and Cloud Storage. Each service in use needs checking, such as
   Firebase Hosting and push notifications.
2. **Move jobs into covered infrastructure.** GitHub is not covered. Training already runs on
   GitHub Actions runners. The daily monitoring check reads answers, age, sex and dates, and under
   HIPAA's de-identification rules dates are identifiers. Both jobs must move into Google Cloud,
   for example as Cloud Run jobs or Vertex AI pipelines.
3. **Audit logs.** Turn on Cloud Audit Logs for data access, and log in the app which doctor
   opened which case.
4. **Retention and deletion.** Decide how long cases and photos are kept, delete them after that,
   and let patients delete their account.
5. **Breach response.** A breach affecting 500 or more people must be reported to the US
   Department of Health and Human Services and to the media. That needs a written plan, a risk
   analysis, policies and staff training.
6. **Other laws.** Health apps outside HIPAA can fall under the US FTC Health Breach Notification
   Rule and state laws such as Washington's My Health My Data Act. For EU users, GDPR requires
   explicit consent for health data, a data protection impact assessment and contracts with every
   processor.

**Feedback loop: designed, not yet built.** The dermatologists' decisions are stored next to the
model's tiers, today only to measure decay (section 7). The planned loop:
1. Export the reviewed cases whose patients said "yes": the photo, preprocessed like the training
   photos; the answers; and the doctor's tier as the label. Patients are replaced by an anonymous
   hash.
2. Save the export as a versioned snapshot, and record it in the model's metadata.
3. Add it to the pool the phone model trains on. `pad_test` stays the fixed benchmark, and the
   same deploy gates (section 4) still decide.

It is not built yet, for three reasons:
- **Too little data.** Production has only a handful of reviewed cases, against 1,946 training
  photos, so it would not change the model.
- **The image model would not learn from it.** The pipeline retrains only the fusion head; the
  image backbone is trained separately on a GPU.
- **The labels are biased.** Doctors review cases the model has already sorted, so the labels
  inherit its bias.

It becomes worthwhile after a few hundred consented reviews, and it must run inside BAA-covered
infrastructure (item 2 of "Still needed before real patients" above).

## 11. Troubleshooting

| Symptom | Fix |
|---|---|
| `Permission denied` in the deploy job | Re-run `deploy/setup_gcp.sh` (step 6 grants `run.developer` and `serviceAccountUser`) |
| Deploy job waits forever | Approval is on: approve it, or run `deploy/approval.sh off` |
| Smoke test: `/health: model not loaded` | The image has no model; check the pipeline's export step and `MODEL_DIR` |
| Doctor login fails on skinsortapp.web.app | Firebase Hosting passes only the `__session` cookie; check `COOKIE` in `src/serving/auth.py` |
| Monitoring says `not-enough-data` | Expected until 30 cases / 20 decisions arrive in the window |
| First request takes ~35 s | Cold start; see section 9 |

---

## Video outline (5–10 minutes, fresh environment)

1. **0:00 What and where.** Cloud deployment on GCP Cloud Run, behind https://skinsortapp.web.app; the diagram above.
2. **0:45 Fresh machine.** Install the tools (section 1), log in, clone, create the venv (section 2).
3. **2:00 Setup.** Run `deploy/setup_gcp.sh`. It reports each step; on the existing project, existing items say `exists` and the rest is applied again unchanged.
4. **3:00 Trigger a deploy.** Make a small change on a branch and open a PR. The change must touch one of the paths in section 4 (for example a comment in `src/`); a docs-only change deploys nothing. Show both required checks, then merge.
5. **3:45 Pipeline.** In Actions, follow the CI gate → train → validate → bias → select → registry gate → compare with the deployed model → push model and image steps.
6. **5:00 Deploy job.** Show `deploy/deploy.sh` at work: the revision without traffic, the smoke-test PASS lines, the switch. Show the Slack message.
7. **6:00 Verify.** `curl /health`, then `curl /triage` with a photo (inference), then the site in a browser: patient sends a photo, doctor reviews it.
8. **7:00 Monitoring.** The Cloud Monitoring dashboard, the uptime check and the alert policies; Cloud Run logs.
9. **8:00 Drift and retraining.**
   - Run `model-monitoring` by hand with `simulate = drift`.
   - Show the report: the inputs that drifted and their PSI values.
   - Show the "Retraining triggered" Slack message, the `model-pipeline-cd` run it started, and the automatic redeploy at the end.
   - Show the "(simulated)" lines on the dashboard.
10. **9:15 Rollback.** Show the revisions list and the one-line rollback; the smoke test protects the site automatically.
