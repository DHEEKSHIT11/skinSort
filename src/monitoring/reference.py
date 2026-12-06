"""Build the drift reference from the phone photos the model was trained on.

    python -m src.monitoring.reference          # -> configs/monitoring_reference.json

Rows: PAD-UFES-20 (phone photos, the deployed model's data) in pad_train + pad_val, the same 1,946
photos its threshold was fitted on. Their brightness / contrast / sharpness were measured by the data
pipeline's image_stats step, with the same method the server uses on uploads (src/intake/quality.py).
The urgent share comes from the exported model's validation metrics (model_info.json).
Re-run it when a new data version (DVC) or model is released.
"""
import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from src.monitoring.drift import build_profile
from src.monitoring.features import training_features

ROOT = Path(__file__).resolve().parents[2]
DATASET = ROOT / "Data-Pipeline" / "data" / "processed" / "dataset.csv"
MODEL_INFO = ROOT / "models" / "triage_model" / "model_info.json"
OUTPUT = ROOT / "configs" / "monitoring_reference.json"
SOURCE, SPLITS = "pad_ufes_20", ("pad_train", "pad_val")


def reference_rows(frame: pd.DataFrame) -> List[Dict[str, Any]]:
    chosen = frame[(frame["source"] == SOURCE) & frame["split"].isin(SPLITS)]
    return [training_features(row) for row in chosen.to_dict("records")]


def build(dataset: Path = DATASET, model_info: Optional[Path] = MODEL_INFO) -> Dict[str, Any]:
    frame = pd.read_csv(dataset, low_memory=False)
    profile = build_profile(reference_rows(frame))
    info = json.loads(model_info.read_text()) if model_info and model_info.exists() else {}
    val = info.get("metrics", {}).get("val", {})
    profile.update(
        source=SOURCE, splits=list(SPLITS), dataset_sha256=hashlib.sha256(dataset.read_bytes()).hexdigest()[:16],
        urgent_share=round(val["flagged_share"], 4) if "flagged_share" in val else None,
        model_run_id=info.get("run_id"))
    return profile


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--model-info", type=Path, default=MODEL_INFO)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    args = parser.parse_args(argv)
    profile = build(args.dataset, args.model_info)
    args.out.write_text(json.dumps(profile, indent=1) + "\n")
    print(f"reference: {profile['rows']} photos ({SOURCE} {', '.join(SPLITS)}), "
          f"urgent share {profile['urgent_share']} -> {args.out}")


if __name__ == "__main__":
    main()
