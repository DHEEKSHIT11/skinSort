"""Prepare model manifests from the repository's frozen DVC outputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


ROLE_SPLITS = {
    "train": {"train", "pad_train"},
    "test": {"test", "pad_test"},
    "fairness_test": {"fairness_test"},
}


def prepare(dataset_csv: Path, images_dir: Path, output_dir: Path) -> dict[str, int]:
    """Write train, test, and fairness JSONL manifests from fixed DVC splits."""
    dataset = pd.read_csv(dataset_csv, low_memory=False)
    required = {"image_id", "urgency", "source", "split", "processed_image"}
    missing = required - set(dataset.columns)
    if missing:
        raise ValueError(f"dataset.csv is missing columns: {sorted(missing)}")

    output_dir.mkdir(parents=True, exist_ok=True)
    counts = {}
    for role, split_names in ROLE_SPLITS.items():
        part = dataset[dataset["split"].isin(split_names)].copy()
        records = []
        for row in part.to_dict("records"):
            path = images_dir / Path(row["processed_image"]).name
            if not path.is_file():
                raise FileNotFoundError(f"Processed image is missing: {path}")
            row["path"] = str(path)
            row["label"] = row["urgency"]
            records.append(row)
        target = output_dir / f"{role}_manifest.jsonl"
        target.write_text("".join(json.dumps(row, default=str) + "\n" for row in records))
        counts[role] = len(records)
    return counts


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-csv", type=Path, required=True)
    parser.add_argument("--images-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("manifests"))
    args = parser.parse_args()
    print(prepare(args.dataset_csv, args.images_dir, args.output_dir))


if __name__ == "__main__":
    main()
