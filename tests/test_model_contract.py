import numpy as np

from src.models.queue_model import policy_score, queue_features
from src.models.severity_baseline import image_feature_names


def test_image_feature_names_match_v2_feature_count():
    assert len(image_feature_names()) == 92


def test_queue_model_accepts_appointment_window_context():
    features = queue_features(
        [{"routine": 0.2, "priority": 0.3, "urgent": 0.5}],
        [4.0],
        [48.0],
        [12.0],
    )

    assert features.shape == (1, 10)
    assert np.isfinite(policy_score(features)).all()

