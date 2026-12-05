from scripts.create_monitoring_baseline import make_baseline
from scripts.monitor_model import monitor


CONFIG = {
    "psi_threshold": 0.20,
    "urgent_recall_floor": 0.80,
    "minimum_labeled_rows": 5,
    "minimum_monitoring_rows": 5,
}


def test_monitor_reports_healthy_window():
    rows = [{"p_urgent": 0.10 + (i % 3) * 0.01, "label_urgent": 0, "urgent": 0} for i in range(10)]
    baseline = make_baseline([row["p_urgent"] for row in rows])
    report = monitor(rows, baseline, CONFIG)
    assert report["status"] == "healthy"
    assert report["retraining_recommended"] is False


def test_monitor_triggers_on_labeled_recall_decay():
    baseline = make_baseline([0.10] * 10)
    rows = [{"p_urgent": 0.10, "label_urgent": 1, "urgent": 0} for _ in range(10)]
    report = monitor(rows, baseline, CONFIG)
    assert report["decay_triggered"] is True
    assert report["retraining_recommended"] is True


def test_monitor_triggers_on_prediction_distribution_shift():
    baseline = make_baseline([0.05] * 20)
    rows = [{"p_urgent": 0.95} for _ in range(20)]
    report = monitor(rows, baseline, CONFIG)
    assert report["drift_triggered"] is True
    assert report["status"] == "retrain_recommended"
