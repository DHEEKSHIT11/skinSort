"""Compare PAD fusion heads on grouped out-of-fold predictions and score the winner on pad_test."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score

from src.training.bias import add_slice_columns, deployed_predictions, slice_report
from src.training.dataset import answer_feature_columns, load_params
from src.training.evaluate import calibration_error, fit_calibration, pick_tau, softmax
from src.training.fit_final import fold_weights, head_logits, out_of_fold, reweight_keys, train_head
from src.training.train import pick_device
from src.training.train_fusion import extract_features, load_image_model
from src.training.tune import with_trial
from src.models.fusion_model import fusion_head_from_checkpoint


def metrics(frame):
    urgent = frame.label == 2
    flagged = frame.pred == 2
    return dict(rows=len(frame), urgent=int(urgent.sum()), urgent_caught=int((flagged & urgent).sum()),
                urgent_auc=roc_auc_score(urgent, frame.p_urgent), urgent_recall=recall_score(urgent, flagged),
                urgent_precision=precision_score(urgent, flagged, zero_division=0), flagged_share=flagged.mean(),
                macro_f1=f1_score(frame.label, frame.pred, average="macro"),
                calibration_error=calibration_error(frame.p_urgent.to_numpy(), urgent.to_numpy()))


def frame_with_probs(rows, probs, split):
    frame = add_slice_columns(rows.reset_index(drop=True))
    frame[["p_routine", "p_priority", "p_urgent"]] = probs
    frame["label"] = frame.urgency.map({"routine": 0, "priority": 1, "urgent": 2})
    frame["eval_split"] = split
    return frame


def apply_policy(frame, p, tau):
    return deployed_predictions(frame, p["pipeline"]["deploy_thresholds"], p["bias"]["group_recall_target"],
                                tau, p["bias"]["min_urgent_cases"])


def assess(rows, probs, params, tau):
    val = frame_with_probs(rows, probs, "val")
    scored, _ = apply_policy(val, params, tau)
    slices = {}
    for col in params["bias"]["slices"]:
        item = slice_report(scored, col, params["bias"]["min_urgent_cases"], params["bias"]["max_recall_gap"])
        if item:
            slices[col] = item["status"]
    return {"pooled_oof": metrics(scored), "pad_val": metrics(scored[scored.split == "pad_val"]),
            "bias": slices, "failed_slices": sum(status == "FAIL" for status in slices.values())}


def run(data, archive_dir, output):
    p = load_params()
    p["data"]["images_dir"] = str((data / "images").resolve())
    p["train"].update(num_workers=0, batch_size=16)
    params_train = p["train"].copy()
    torch.set_num_threads(4)
    base = next(archive_dir.glob("mlruns/1/models/*/artifacts/artifacts"))
    image_weights = base / "1/best.pt"
    base_head = torch.load(base / "0/best.pt", map_location="cpu", weights_only=True)
    old = pd.read_csv(archive_dir / "outputs/evaluation/fusion_oof_rw/predictions.csv")
    rows = pd.read_csv(data / "phone.csv")
    dev = rows[rows.split.isin(["pad_train", "pad_val"])].reset_index(drop=True)
    test = rows[rows.split == "pad_test"].reset_index(drop=True)
    if set(dev.patient_id) & set(test.patient_id) or set(dev.group_id) & set(test.group_id):
        raise ValueError("Patient or lesion overlap")
    dev_saved = old[old.eval_split == "val"].set_index("image_id").loc[dev.image_id]
    if not np.array_equal(dev_saved.urgency, dev.urgency):
        raise ValueError("Archived labels differ from the development set")
    device = pick_device()
    image_model = load_image_model(p, image_weights, device)
    print(f"Extracting features for {len(dev)} development images on {device}", flush=True)
    features = extract_features(image_model, dev, p, device)
    labels = features[2].numpy()
    groups = dev.group_id.to_numpy()
    if dev.groupby("patient_id").group_id.nunique().max() != 1:
        raise ValueError("A patient crosses validation groups")
    reweight = reweight_keys(dev, p["pipeline"]["reweight"])
    old_probs = dev_saved[["p_routine", "p_priority", "p_urgent"]].to_numpy()
    ref = "archived_fusion_oof_rw"
    candidates = {ref: assess(dev, old_probs, p, base_head["tau"])}
    fitted = {ref: (base_head, old_probs)}
    # Evaluate the incumbent and three heads under the same validation selection rule.
    # All heads use the same image weights and grouped folds.
    for name, lr, width, dropout in [("compact", .0003, 32, .3), ("regularized", .0003, 64, .5),
                                     ("wide", .0002, 128, .4)]:
        settings = dict(lr=lr, hidden_dim=width, dropout=dropout, urgent_weight=3.0,
                        weight_decay=params_train["weight_decay"])
        cfg = with_trial(p, settings)
        cfg["train"]["batch_size"] = 32
        print(f"Fitting {name} across five patient-grouped folds", flush=True)
        cv = out_of_fold(cfg, features, groups, reweight)
        temp, offsets = fit_calibration(cv["oof_logits"], labels)
        probs = softmax(cv["oof_logits"], (temp, offsets))
        tau = pick_tau(probs[:, 2], labels == 2, p["evaluate"]["pad_urgent_recall_target"])
        candidates[name] = dict(**assess(dev, probs, p, tau), settings=settings, epochs=cv["epochs"])
        fitted[name] = ((cfg, cv["epochs"], temp, offsets, tau), probs)
        print(name, candidates[name]["pad_val"], flush=True)
    eligible = [n for n,v in candidates.items()
                if v["pad_val"]["calibration_error"] <= p["evaluate"]["max_calibration_error"]
                and v["pooled_oof"]["urgent"] >= p["selection"]["min_tau_urgent_cases"]]
    if not eligible:
        raise ValueError("No candidate passed validation calibration and support checks")
    best_auc = max(candidates[n]["pad_val"]["urgent_auc"] for n in eligible)
    close = [n for n in eligible if candidates[n]["pad_val"]["urgent_auc"] >=
             best_auc - p["selection"]["max_auc_drop_for_bias"]]
    winner = min(close, key=lambda n: (candidates[n]["failed_slices"], -candidates[n]["pad_val"]["urgent_auc"]))
    print("Validation winner:", winner, flush=True)
    fit, oof_probs = fitted[winner]
    if winner == ref:
        ckpt = base_head
    else:
        cfg, epochs, temp, offsets, tau = fit
        w = fold_weights(reweight, features[2], np.arange(len(labels)), 2)
        head = train_head(cfg, features, epochs, p["seed"], sample_weights=w)
        ckpt = dict(state_dict=head.state_dict(), hidden_dim=cfg["fusion"]["hidden_dim"],
                    num_image_features=features[0].shape[1], answer_columns=answer_feature_columns(p),
                    classes=p["data"]["classes"], backbone=base_head["backbone"], tau=float(tau),
                    epoch=epochs, temperature=float(temp), class_offset=offsets.tolist())
    # Open test images only after the winner has been fixed.
    test_features = extract_features(image_model, test, p, device)
    head = fusion_head_from_checkpoint(p, ckpt).eval()
    logits = head_logits(head, test_features[0], test_features[1])
    test_probs = softmax(logits, (ckpt["temperature"], np.array(ckpt["class_offset"])))
    all_preds = pd.concat([frame_with_probs(dev, oof_probs, "val"), frame_with_probs(test, test_probs, "test")],
                          ignore_index=True)
    scored, thresholds = apply_policy(all_preds, p, ckpt["tau"])
    summary = dict(winner=winner, github_artifact_id=15508140940, candidates=candidates,
                   selection="Validation calibration and support filters, fewest failing slices within 0.02 of top pad_val AUC, then highest AUC.",
                   pad_test=metrics(scored[scored.eval_split == "test"]),
                   backbone_sha256=hashlib.sha256(image_weights.read_bytes()).hexdigest(),
                   data="PAD-UFES-20 v1, archived image IDs, original grouped splits; frozen repository backbone")
    output.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(image_weights, output / "backbone.pt")
    ckpt["image_checkpoint"] = "backbone.pt"
    torch.save(ckpt, output / "fusion.pt")
    shutil.copyfile(base / "params.yaml", output / "params.yaml")
    (output / "thresholds.json").write_text(json.dumps(dict(global_tau=float(ckpt["tau"]), group_taus=thresholds), indent=2))
    (output / "metrics.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    print(summary["pad_test"], flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ["data", "archive_dir", "output"]:
        ap.add_argument(key, type=Path)
    run(**vars(ap.parse_args()))
