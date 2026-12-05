"""Rebuild only the frozen PAD split using public raw images and SkinSort run metadata."""

import argparse
import io
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import yaml


def rebuild(repo, archive, dest):
    data = repo / "Data-Pipeline"
    sys.path.insert(0, str(data))
    from scripts.preprocess.harmonize import parse_answer
    from scripts.preprocess.split import build_splits, check_no_leakage
    from scripts.preprocess.transform import transform_image

    params = yaml.safe_load((data / "params.yaml").read_text())
    with zipfile.ZipFile(archive) as z:
        rows = pd.read_csv(io.BytesIO(z.read("outputs/evaluation/fusion_oof_rw/predictions.csv")))
    if rows.image_id.duplicated().any() or set(rows.source) != {"pad_ufes_20"}:
        raise ValueError("Unexpected archived image population")
    rows["split"] = build_splits(rows, params["preprocess"]["split"]["ratios"], params["seed"])
    check_no_leakage(rows)
    if not (rows["split"].eq("pad_test") == rows.eval_split.eq("test")).all():
        raise ValueError("Reconstructed test membership differs from the archived run")
    if not rows.groupby("patient_id")["split"].nunique().eq(1).all():
        raise ValueError("A patient appears in multiple splits")
    if rows.split.value_counts().to_dict() != {"pad_train": 1601, "pad_val": 345, "pad_test": 339}:
        raise ValueError("Unexpected split counts")
    # Discard old predictions and keep labels from the versioned diagnosis mapping.
    rows = rows.drop(columns=["eval_split", "label", "p_routine", "p_priority", "p_urgent", "pred"])
    raw = data / "data/raw/pad_ufes_20"
    meta = pd.read_csv(raw / "metadata.csv").set_index("img_id", verify_integrity=True)
    answers = meta.loc[rows.source_image_id + ".png"].reset_index(drop=True)
    if not (answers.diagnostic == rows.diagnosis_raw).all():
        raise ValueError("Public metadata differs from the archived diagnosis")
    for column in ["itch", "grew", "hurt", "changed", "bleed", "elevation"]:
        rows["q_" + column] = parse_answer(answers[column])
        rows["q_" + column + "_missing"] = rows["q_" + column].isna().astype(int)
    (dest / "images").mkdir(parents=True, exist_ok=True)
    cfg = params["preprocess"]["transform"]
    def convert(row):
        result = transform_image((data / "data/raw" / row.image_path, dest / row.processed_image),
                                 cfg["image_size"], cfg["color_constancy_power"], cfg["jpeg_quality"])
        if result:
            raise ValueError(f"{row.image_id}: {result}")
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(convert, rows.itertuples(index=False)))
    rows.to_csv(dest / "phone.csv", index=False)
    print(rows.split.value_counts().to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ["repo", "archive", "dest"]:
        parser.add_argument(arg, type=Path)
    rebuild(**vars(parser.parse_args()))
