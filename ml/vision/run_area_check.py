"""How wrong is the water AREA, and how often does the low-high range contain the labelled area?

  python -m ml.vision.run_area_check --root <Sen1Floods11/india> --model models/vision/sen1floods11_pixel_xgb.json

By default only the VALID chips are shown, for several margins, so the margin can be chosen without looking at test.
Add --include-test --margin X to score the test chips once with the chosen margin.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ml.vision.analyze import analyze_chip
from ml.vision.pixel_classifier import load_model
from ml.vision.sen1floods11 import list_pairs, masked_target, read_pair


def check_split(model, root, split, threshold, margin):
    rows = []
    for image_path, label_path in list_pairs(root, split):
        image, label, geo = read_pair(image_path, label_path)
        summary, score = analyze_chip(model, image, geo, threshold=threshold, uncertain_margin=margin)
        target = masked_target(image, label)
        usable = target >= 0                      # only pixels that also have a label can be compared
        s = score[usable]
        truth = int((target[usable] == 1).sum())
        px_km2 = summary["pixel_area_m2"] / 1e6
        rows.append({
            "chip": image_path.name, "truth_km2": truth * px_km2,
            "best_km2": int((s >= threshold).sum()) * px_km2,
            "low_km2": int((s >= threshold + margin).sum()) * px_km2,
            "high_km2": int((s >= threshold - margin).sum()) * px_km2,
        })
    return rows


def summarize(rows):
    truth = sum(r["truth_km2"] for r in rows)
    best = sum(r["best_km2"] for r in rows)
    inside = sum(r["low_km2"] <= r["truth_km2"] <= r["high_km2"] for r in rows)
    mae = float(np.mean([abs(r["best_km2"] - r["truth_km2"]) for r in rows]))
    return {"chips": len(rows), "total_truth_km2": truth, "total_best_km2": best,
            "total_error_pct": 100.0 * (best - truth) / truth if truth else float("nan"),
            "mean_abs_error_km2_per_chip": mae, "chips_truth_inside_range": inside,
            "range_mean_width_km2": float(np.mean([r["high_km2"] - r["low_km2"] for r in rows]))}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--model", required=True, type=Path)
    ap.add_argument("--margin", type=float, default=0.15)
    ap.add_argument("--include-test", action="store_true")
    args = ap.parse_args()

    model = load_model(args.model)
    threshold = json.loads(args.model.with_suffix(".meta.json").read_text(encoding="utf-8"))["hyperparameters"]["threshold"]
    print(f"model threshold {threshold}")
    print("VALID chips, by margin")
    print("margin  total_truth_km2  total_pred_km2  total_error_%  mean_abs_err_km2  truth_inside_range  mean_range_width_km2")
    for m in (0.05, 0.10, 0.15, 0.20, 0.25):
        s = summarize(check_split(model, args.root, "valid", threshold, m))
        print(f"{m:.2f}    {s['total_truth_km2']:14.2f}  {s['total_best_km2']:14.2f}  {s['total_error_pct']:12.1f}  "
              f"{s['mean_abs_error_km2_per_chip']:16.3f}  {s['chips_truth_inside_range']:>2}/{s['chips']:<2}              {s['range_mean_width_km2']:.3f}")
    if args.include_test:
        rows = check_split(model, args.root, "test", threshold, args.margin)
        print(f"\nTEST chips at margin {args.margin} (look once; do not tune on this)")
        print("chip                          truth_km2  best_km2  low_km2  high_km2  inside")
        for r in rows:
            print(f"{r['chip']:28} {r['truth_km2']:9.3f} {r['best_km2']:9.3f} {r['low_km2']:8.3f} {r['high_km2']:9.3f}  {r['low_km2'] <= r['truth_km2'] <= r['high_km2']}")
        s = summarize(rows)
        print({k: round(v, 3) if isinstance(v, float) else v for k, v in s.items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
