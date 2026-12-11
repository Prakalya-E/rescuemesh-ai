"""Fit the VH threshold on train, tune-check on valid, then score test ONCE.

  python -m ml.vision.run_baseline --root <Sen1Floods11/india> --out reports/vision_baseline.json

Refuses to overwrite an existing --out file. Needs tifffile (vision environment).
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from ml.vision import baseline
from ml.vision.sen1floods11 import list_pairs, read_pair


def load(root, split):
    return [read_pair(i, l)[:2] for i, l in list_pairs(root, split)]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    if args.out.exists():
        sys.exit(f"Refusing to overwrite {args.out}")

    train, valid, test = (load(args.root, s) for s in ("train", "valid", "test"))
    threshold, fit_iou = baseline.fit_vh_threshold(train)
    report = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "method": "predict water where VH (dB) < threshold; threshold fitted on train pixels only",
        "dataset_root": str(args.root),
        "pixels_excluded": "NaN image pixels and label -1",
        "train_water_iou_at_fit": fit_iou,
        "train": baseline.evaluate(train, threshold),
        "valid": baseline.evaluate(valid, threshold),
        "test": baseline.evaluate(test, threshold),
        "caveats": [
            "14 test chips only; scores are noisy and are not a production accuracy claim.",
            "Water share differs by split (about 8.8% train, 12.0% valid, 18.7% test).",
            "A trained model must beat this baseline on valid before it is worth keeping.",
        ],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    for split in ("train", "valid", "test"):
        r = report[split]
        print(f"{split:5} IoU(water)={r['iou_water']:.3f} mIoU={r['mean_iou']:.3f} "
              f"precision={r['precision_water']:.3f} recall={r['recall_water']:.3f} pixels={r['pixels_scored']}")
    print(f"threshold VH < {threshold:.2f} dB; written {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
