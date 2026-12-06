"""Model monitoring (src/monitoring): drift, decay, the retrain decision and its outputs.

Live-like cases are sampled from the committed reference (configs/monitoring_reference.json), so the
tests need neither the DVC data nor the model. "Drifted" cases change some inputs on purpose.
"""
import json
import random
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
import yaml

from src.monitoring import check, cloud_metrics, simulate
from src.monitoring.decay import decay_report
from src.monitoring.drift import build_profile, drift_report, psi
from src.monitoring.features import ANSWERS, answer_state, case_features, sex_state, training_features
from src.queue.ranker import Case
from src.queue.store import CaseStore
from tests.test_queue_api import PHOTO, make_client

ROOT = Path(__file__).resolve().parents[1]
CFG = yaml.safe_load((ROOT / "configs" / "monitoring.yaml").read_text())
PROFILE = json.loads((ROOT / "configs" / "monitoring_reference.json").read_text())
NOW = datetime(2026, 12, 6, 12, 0, tzinfo=timezone.utc)


sample_value = simulate.sample_value


def like_training(rng, darker=0.0, answers_yes=False):
    """A stored case (as the server saves it) that looks like the training photos, optionally shifted."""
    num, cat = PROFILE["numeric"], PROFILE["categorical"]
    pick = lambda name: rng.choices(list(cat[name]["shares"]), weights=list(cat[name]["shares"].values()))[0]  # noqa: E731
    answers = {q: ("yes" if answers_yes else pick(q)) for q in ANSWERS}
    details = {q: v for q, v in answers.items() if v != "unanswered"}
    sex = pick("sex")
    if sex != "unknown":
        details["sex"] = sex
    details["age"] = str(int(sample_value(num["age"], rng)))
    stats = {name: sample_value(num[name], rng) for name in ("brightness", "contrast", "sharpness")}
    stats["brightness"] -= darker
    return details, stats


def fill(store, n, rng, urgent_share=0.52, **shift):
    for i in range(n):
        details, stats = like_training(rng, **shift)
        tier = "urgent" if rng.random() < urgent_share else "priority"
        store.add_case(Case(f"c{i:04d}", tier, 0.5, NOW - timedelta(hours=i)), "model", details, f"c{i}.jpg",
                       photo_stats=stats)


# ---- reading inputs the same way on both sides ----

def test_answers_from_training_rows_and_live_cases_mean_the_same():
    assert [answer_state(v) for v in (1.0, 0.0, float("nan"), None)] == ["yes", "no", "unanswered", "unanswered"]
    assert [answer_state(v) for v in ("yes", "no", "7", "0", "")] == ["yes", "no", "yes", "no", "unanswered"]
    assert [sex_state(v) for v in ("female", "MALE", None, "other")] == ["female", "male", "unknown", "unknown"]
    row = {"brightness": 140.0, "contrast": 20.0, "sharpness": 60.0, "age": 61.0, "sex": "male", "q_itch": 1.0}
    case = {"details": {"age": "61", "sex": "male", "q_itch": "6"},
            "photo_stats": {"brightness": 140.0, "contrast": 20.0, "sharpness": 60.0}}
    assert training_features(row) == case_features(case)


def test_psi_is_zero_for_the_same_mix_and_large_for_a_different_one():
    assert psi([0.5, 0.5], [0.5, 0.5]) == pytest.approx(0)
    assert psi([0.5, 0.5], [0.9, 0.1]) > 0.25


def test_the_committed_reference_is_the_deployed_models_phone_photos():
    assert PROFILE["rows"] == 1946 and PROFILE["source"] == "pad_ufes_20"
    assert set(PROFILE["numeric"]) == {"brightness", "contrast", "sharpness", "age"}
    assert 0.3 < PROFILE["urgent_share"] < 0.7


# ---- the decision ----

def test_cases_like_the_training_photos_do_not_trigger_anything():
    store = CaseStore()
    fill(store, 300, random.Random(1))
    report = check.evaluate(store, PROFILE, CFG, NOW)
    assert report["status"] in ("ok", "warning") and report["reasons"] == []
    assert report["drift"]["drifted_inputs"] == [] and report["drift"]["max_psi"] < CFG["psi_drift"]


def test_darker_photos_and_different_answers_trigger_retraining():
    store = CaseStore()
    fill(store, 300, random.Random(2), darker=45, answers_yes=True)
    report = check.evaluate(store, PROFILE, CFG, NOW)
    assert report["status"] == "retrain"
    assert "brightness" in report["drift"]["drifted_inputs"] and "data drift" in report["reasons"][0]


def test_a_jump_in_urgent_flags_is_prediction_drift():
    store = CaseStore()
    fill(store, 200, random.Random(3), urgent_share=0.95)
    report = check.evaluate(store, PROFILE, CFG, NOW)
    assert report["drift"]["prediction"]["status"] == "drift" and report["status"] == "retrain"


def test_too_few_cases_is_not_a_reason_to_retrain():
    store = CaseStore()
    fill(store, 5, random.Random(4), darker=80)
    report = check.evaluate(store, PROFILE, CFG, NOW)
    assert report["status"] == "not-enough-data" and report["reasons"] == []


def test_cases_outside_the_window_are_ignored():
    store = CaseStore()
    details, stats = like_training(random.Random(5), darker=80)
    store.add_case(Case("old", "urgent", 0.9, NOW - timedelta(days=45)), "model", details, "old.jpg", photo_stats=stats)
    assert check.evaluate(store, PROFILE, CFG, NOW)["drift"]["cases"] == 0


# ---- decay from the dermatologists' decisions ----

def decisions(pairs, when=NOW):
    return [{"case_id": f"d{i}", "model_tier": m, "final_tier": f, "agreed": m == f,
             "decided_at": (when - timedelta(hours=i)).isoformat()} for i, (m, f) in enumerate(pairs)]


def test_missed_urgent_cases_mean_decay():
    pairs = [("priority", "urgent")] * 6 + [("urgent", "urgent")] * 6 + [("routine", "routine")] * 10
    report = decay_report(decisions(pairs), {}, NOW - timedelta(days=30), CFG)
    assert report["urgent_recall"] == 0.5 and report["status"] == "decay"
    assert report["reasons"] and "urgent recall 0.50" in report["reasons"][0]


def test_a_cautious_model_that_doctors_often_lower_is_a_warning_not_decay():
    pairs = [("urgent", "urgent")] * 10 + [("urgent", "priority")] * 20
    report = decay_report(decisions(pairs), {}, NOW - timedelta(days=30), CFG)
    assert report["urgent_recall"] == 1.0 and report["status"] == "warning" and report["reasons"] == []


def test_fallback_scored_cases_and_old_decisions_are_left_out():
    pairs = [("priority", "urgent")] * 30
    fallback = {f"d{i}": "fallback" for i in range(30)}
    assert decay_report(decisions(pairs), fallback, NOW - timedelta(days=30), CFG)["decisions"] == 0
    old = decisions(pairs, when=NOW - timedelta(days=60))
    assert decay_report(old, {}, NOW - timedelta(days=30), CFG)["status"] == "not enough data"


# ---- outputs: report files, GitHub step outputs, Cloud Monitoring ----

def test_main_writes_the_report_and_the_github_outputs(tmp_path, monkeypatch):
    db = tmp_path / "queue.db"
    fill(CaseStore(str(db)), 300, random.Random(6), darker=45, answers_yes=True)
    monkeypatch.setenv("QUEUE_DB", str(db))
    monkeypatch.delenv("CASE_STORE", raising=False)
    monkeypatch.setenv("GITHUB_OUTPUT", str(tmp_path / "out.txt"))
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(tmp_path / "summary.md"))
    assert check.main(["--out", str(tmp_path / "report")]) == 0
    assert json.loads((tmp_path / "report" / "report.json").read_text())["status"] == "retrain"
    outputs = (tmp_path / "out.txt").read_text()
    assert "status=retrain\n" in outputs and "reasons=data drift" in outputs
    assert "| brightness |" in (tmp_path / "summary.md").read_text()


def test_cloud_metrics_skip_missing_numbers_and_post_the_rest():
    sent = {}

    class Session:
        def post(self, url, json, timeout):
            sent.update(url=url, body=json)
            return type("R", (), {"raise_for_status": lambda self: None})()

    count = cloud_metrics.write("proj", {"urgent_recall": None, "override_rate": 0.4, "retrain_needed": 1.0},
                                NOW, session=Session())
    assert count == 2 and sent["url"].endswith("/projects/proj/timeSeries")
    names = [s["metric"]["type"] for s in sent["body"]["timeSeries"]]
    assert names == ["custom.googleapis.com/skinsort/override_rate", "custom.googleapis.com/skinsort/retrain_needed"]


def test_build_profile_bins_numbers_at_the_deciles():
    rows = [{"brightness": float(i), "contrast": 1.0, "sharpness": 1.0, "age": 50.0, "sex": "male",
             **{q: "yes" for q in ANSWERS}} for i in range(100)]
    profile = build_profile(rows)
    assert len(profile["numeric"]["brightness"]["edges"]) == 9
    assert drift_report(profile, rows, {**CFG, "min_cases": 10})["inputs"]["brightness"]["psi"] == pytest.approx(0)


# ---- the server keeps the photo measurements ----

def test_a_sent_case_keeps_its_photo_measurements():
    client = make_client({"triage": "urgent", "probabilities": {"urgent": 0.8}})
    case_id = client.post("/cases", files=PHOTO).json()["case_id"]
    stats = client.app.state.queue_store.get_case(case_id)["photo_stats"]
    assert set(stats) == {"width", "height", "brightness", "contrast", "sharpness"}


# ---- simulated runs (demo of the automatic trigger, src/monitoring/simulate.py) ----

@pytest.mark.parametrize("kind,reason", [("drift", "data drift"), ("decay", "urgent recall"), ("both", "data drift")])
def test_each_simulated_problem_triggers_retraining(kind, reason):
    report = check.evaluate(simulate.simulated_store(PROFILE, kind, NOW), PROFILE, CFG, NOW)
    assert report["status"] == "retrain" and reason in report["reasons"][0]


def test_a_simulated_queue_without_a_shift_is_healthy():
    store = simulate.simulated_store(PROFILE, "both", NOW, shift=0.0, decay=0.0)
    report = check.evaluate(store, PROFILE, CFG, NOW)
    assert report["reasons"] == [] and report["decay"]["urgent_recall"] >= 0.7
    with pytest.raises(ValueError):
        simulate.simulated_store(PROFILE, "flood", NOW)


def test_a_simulated_run_is_labelled_everywhere(tmp_path, monkeypatch):
    monkeypatch.setenv("GITHUB_OUTPUT", str(tmp_path / "out.txt"))
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(tmp_path / "summary.md"))
    monkeypatch.setenv("QUEUE_DB", str(tmp_path / "never-opened.db"))
    assert check.main(["--simulate", "drift", "--out", str(tmp_path / "report")]) == 0
    report = json.loads((tmp_path / "report" / "report.json").read_text())
    assert report["simulated"] == "drift" and report["reasons"][0].startswith("[simulated drift]")
    assert "simulated=drift\n" in (tmp_path / "out.txt").read_text()
    assert "SIMULATED drift" in (tmp_path / "summary.md").read_text()
    assert not (tmp_path / "never-opened.db").exists()             # the live queue is not read


def test_simulated_history_goes_to_separate_metrics_oldest_first():
    posts = []

    class Session:
        def post(self, url, json, timeout):
            posts.append(json["timeSeries"])
            return type("R", (), {"raise_for_status": lambda self: None})()

    points = simulate.history("proj", PROFILE, CFG, hours=6, now=NOW, session=Session())
    assert [p["status"] for p in points][0] != "retrain" and points[-1]["status"] == "retrain"
    types = {s["metric"]["type"] for batch in posts for s in batch}
    assert types and all(t.startswith(simulate.SIM_PREFIX) for t in types)
    ends = [batch[0]["points"][0]["interval"]["endTime"] for batch in posts]
    assert ends == sorted(ends) and len(ends) == 7
