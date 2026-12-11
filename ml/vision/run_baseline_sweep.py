"""Speckle-smoothing sweep for the VH-threshold baseline.

For every (window size, averaging domain): fit the threshold on TRAIN, score VALID.
The best setting by VALID pooled water IoU is then scored on TEST exactly once.

  python -m ml.vision.run_baseline_sweep --root <Sen1Floods11/india> --out reports/vision_baseline_sweep.json

Refuses to overwrite an existing --out file. Needs tifffile (vision environment).
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from ml.vision import baseline
from ml.vision.run_baseline import load


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    if args.out.exists():
        sys.exit(f"Refusing to overwrite {args.out}")

    train, valid, test = (load(args.root, s) for s in ("train", "valid", "test"))
    rows = baseline.sweep(train, valid)
    best = max(rows, key=lambda r: r["valid"]["iou_water"])
    threshold = best["valid"]["threshold_db"]
    test_scores = baseline.evaluate(test, threshold, best["k"], best["domain"])
    reference = next(r for r in rows if r["k"] == 1 and r["domain"] == "db")

    report = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "method": "VH threshold after optional k x k speckle smoothing; threshold fitted on train, setting chosen on valid",
        "dataset_root": str(args.root),
        "settings_compared": len(rows),
        "reference_unsmoothed_valid_water_iou": reference["valid"]["iou_water"],
        "sweep": rows,
        "chosen": {"k": best["k"], "domain": best["domain"], "threshold_db": threshold},
        "test_scored_once": test_scores,
        "caveats": [
            "The setting was chosen among %d candidates on only 14 valid chips, so a small gain may be selection noise." % len(rows),
            "14 test chips, all from one north-east India region; not a production accuracy claim.",
        ],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("domain  k   thr_dB  trainIoU  validIoU  validPrec  validRecall")
    for r in rows:
        v = r["valid"]
        print(f"{r['domain']:6} {r['k']:2}  {v['threshold_db']:6.2f}  {r['train_water_iou_at_fit']:.3f}     {v['iou_water']:.3f}     "
              f"{v['precision_water']:.3f}      {v['recall_water']:.3f}")
    t = test_scores
    print(f"chosen: k={best['k']} domain={best['domain']} thr={threshold:.2f} dB")
    print(f"test (scored once): IoU(water)={t['iou_water']:.3f} mIoU={t['mean_iou']:.3f} "
          f"precision={t['precision_water']:.3f} recall={t['recall_water']:.3f}; written {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
