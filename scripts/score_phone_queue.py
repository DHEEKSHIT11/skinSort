"""Score a JSON list of research cases with the selected model and the appointment queue."""
import argparse
import json
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

from src.queue.ranker import AppointmentRequest, QueueRanker, RankingConfig, SeverityPrediction
from src.serving.triage_model import TriageModel


def score(cases, model_dir, now=None):
    if not cases:
        return []
    if len({c["case_id"] for c in cases}) != len(cases):
        raise ValueError("Provide a unique case_id per image")
    model = TriageModel()
    names = {"image_checkpoint": "backbone.pt", "fusion_checkpoint": "fusion.pt",
             "params": "params.yaml", "group_thresholds": "thresholds.json"}
    model.load_context(SimpleNamespace(artifacts={k: str(model_dir / v) for k, v in names.items()}))
    requests, outputs = [], {}
    for start in range(0, len(cases), 8):
        batch = cases[start:start + 8]
        predictions = model.predict(None, pd.DataFrame(batch)).to_dict("records")
        for case, pred in zip(batch, predictions):
            severity = SeverityPrediction(pred["p_routine"], pred["p_priority"], pred["p_urgent"],
                                         calibrated_threshold=pred["tau"])
            times = {k: datetime.fromisoformat(case[k]) if case.get(k) else None
                     for k in ("earliest_at", "latest_at")}
            requests.append(AppointmentRequest(case["case_id"], datetime.fromisoformat(case["submitted_at"]),
                                               severity, **times))
            outputs[case["case_id"]] = pred
    ranked = QueueRanker(RankingConfig.load()).rank_many(requests, now)
    return [{**asdict(row), **outputs[row.case_id]} for row in ranked]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", type=Path)
    parser.add_argument("--model-dir", type=Path, default=Path("artifacts/phone_fusion"))
    parser.add_argument("--now", type=datetime.fromisoformat)
    args = parser.parse_args()
    result = score(json.loads(args.cases.read_text()), args.model_dir, args.now)
    print(json.dumps(result, indent=2, allow_nan=False))
