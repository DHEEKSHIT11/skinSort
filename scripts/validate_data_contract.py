"""Validate the processed-data contract consumed by the canonical model pipeline."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import yaml


REQUIRED_COLUMNS = {
    "image_id", "source", "urgency", "split", "group_id", "phash",
    "processed_image",
}
EXPECTED_SPLITS = {
    "train", "val", "test", "pad_train", "pad_val", "pad_test", "fairness_test",
}


def validate(dataset_csv: Path, images_dir: Path) -> dict[str, object]:
    if not dataset_csv.is_file():
        raise FileNotFoundError(f"Processed dataset is missing: {dataset_csv}")
    if not images_dir.is_dir():
        raise FileNotFoundError(f"Processed image directory is missing: {images_dir}")

    df = pd.read_csv(dataset_csv, low_memory=False)
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"dataset.csv is missing columns: {sorted(missing)}")
    if df.empty:
        raise ValueError("dataset.csv is empty")
    if set(df["split"].dropna()) != EXPECTED_SPLITS:
        raise ValueError(
            f"Unexpected split set: {sorted(df['split'].dropna().unique())}; "
            f"expected {sorted(EXPECTED_SPLITS)}"
        )
    if df["urgency"].isna().any():
        raise ValueError("urgency contains missing labels")

    for key in ("group_id", "phash"):
        spread = df.groupby(key)["split"].nunique()
        leaked = spread[spread > 1]
        if not leaked.empty:
            raise ValueError(f"{key} leakage across splits: {leaked.index[:3].tolist()}")

    missing_images = [
        image_id for image_id in df["image_id"].astype(str)
        if not (images_dir / f"{image_id}.jpg").is_file()
    ]
    if missing_images:
        raise FileNotFoundError(
            f"{len(missing_images)} processed images are missing, e.g. {missing_images[:3]}"
        )

    return {
        "rows": int(len(df)),
        "images": int(len(df)),
        "splits": {name: int((df["split"] == name).sum()) for name in sorted(EXPECTED_SPLITS)},
        "labels": {name: int((df["urgency"] == name).sum()) for name in sorted(df["urgency"].unique())},
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-csv", type=Path)
    parser.add_argument("--images-dir", type=Path)
    args = parser.parse_args()
    if args.dataset_csv is None or args.images_dir is None:
        params = yaml.safe_load(Path("params.yaml").read_text())
        args.dataset_csv = Path(params["data"]["dataset_csv"])
        args.images_dir = Path(params["data"]["images_dir"])
    print(validate(args.dataset_csv, args.images_dir))


if __name__ == "__main__":
    main()
