"""Train, tune and score the pixel classifier.

  python -m ml.vision.run_pixel_classifier --root <Sen1Floods11/india> \
      --out reports/vision_pixel_classifier.json --model-out models/vision/sen1floods11_pixel_xgb.json

Models are trained on TRAIN, the setting is chosen on VALID, and TEST is scored exactly once.
Refuses to overwrite any output. Needs tifffile and xgboost (vision environment).
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from ml.vision import baseline, pixel_classifier as pc
from ml.vision.sen1floods11 import list_pairs, masked_target, read_pair


def load_split(root, split):
    pairs = list_pairs(root, split)
    chips = [read_pair(i, l)[:2] for i, l in pairs]
    feats = [pc.pixel_features(image) for image, _ in chips]
    targets = [masked_target(image, label).ravel() for image, label in chips]
    return chips, feats, targets, [i.name for i, _ in pairs]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--model-out", required=True, type=Path)
    args = ap.parse_args()
    for p in (args.out, args.model_out, args.model_out.with_suffix(".meta.json")):
        if p.exists():
            sys.exit(f"Refusing to overwrite {p}")

    train_chips, tr_f, tr_t, train_names = load_split(args.root, "train")
    valid_chips, va_f, va_t, _ = load_split(args.root, "valid")
    test_chips, te_f, te_t, _ = load_split(args.root, "test")

    # reference: the smoothed threshold baseline, refitted the same way
    ref_thr, _ = baseline.fit_vh_threshold(train_chips, 5, "db")
    reference = {"valid": baseline.evaluate(valid_chips, ref_thr, 5, "db"), "test": baseline.evaluate(test_chips, ref_thr, 5, "db")}

    rows, models = pc.sweep(tr_f, tr_t, va_f, va_t)
    best = max(rows, key=lambda r: r["valid"]["iou_water"])
    model = models[(best["max_depth"], best["n_estimators"])]
    test_scores = pc.metrics_at(pc.score_chips(model, te_f, te_t), best["threshold"])
    importances = dict(zip(pc.FEATURE_NAMES, [float(v) for v in model.feature_importances_]))

    import xgboost
    report = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "method": "XGBoost per-pixel classifier on 7 radar features; trained on train, setting chosen on valid, test scored once",
        "dataset_root": str(args.root),
        "settings_compared": len(rows),
        "reference_smoothed_threshold": {"threshold_db": ref_thr, **reference},
        "sweep": rows,
        "chosen": {k: best[k] for k in ("max_depth", "n_estimators", "threshold")},
        "valid_at_chosen": best["valid"],
        "test_scored_once": test_scores,
        "feature_importance": importances,
        "caveats": [
            "Chosen among %d settings on 14 valid chips; small gains may be selection noise." % len(rows),
            "14 test chips, all from one north-east India region; not a production accuracy claim.",
            "The output is a ranking score, not a calibrated probability.",
        ],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    meta = {
        "name": "sen1floods11_pixel_xgb", "created_utc": report["generated_utc"],
        "task": "per-pixel water vs not-water from Sentinel-1 VV/VH (dB)",
        "feature_names": list(pc.FEATURE_NAMES), "hyperparameters": report["chosen"],
        "xgboost_version": xgboost.__version__, "numpy_version": np.__version__, "seed": 0,
        "training_chips": train_names, "training_data": "Sen1Floods11 hand-labelled India chips, train split",
        "valid": best["valid"], "test_scored_once": test_scores,
        "intended_input": "Sentinel-1 IW GRD, VV and VH in dB, ~10 m pixels",
        "limitations": [
            "Trained on 22 chips from one north-east India region (about 25.7-27.3 N, 92.4-93.9 E).",
            "Output is an uncalibrated score. Not an official flood map or warning.",
        ],
    }
    pc.save_model(model, args.model_out, meta)

    print("depth trees thr   trainIoU validIoU validPrec validRecall")
    for r in rows:
        v, t = r["valid"], r["train"]
        print(f"{r['max_depth']:5} {r['n_estimators']:5} {r['threshold']:.1f}   {t['iou_water']:.3f}    {v['iou_water']:.3f}    "
              f"{v['precision_water']:.3f}     {v['recall_water']:.3f}")
    ref_v, ref_t = reference["valid"], reference["test"]
    print(f"reference (5x5 smoothed threshold): valid IoU={ref_v['iou_water']:.3f}  test IoU={ref_t['iou_water']:.3f}")
    print(f"chosen: depth={best['max_depth']} trees={best['n_estimators']} score>={best['threshold']}")
    t = test_scores
    print(f"test (scored once): IoU(water)={t['iou_water']:.3f} mIoU={t['mean_iou']:.3f} precision={t['precision_water']:.3f} recall={t['recall_water']:.3f}")
    print("feature importance:", {k: round(v, 3) for k, v in sorted(importances.items(), key=lambda kv: -kv[1])})
    print(f"written {args.out} and {args.model_out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
