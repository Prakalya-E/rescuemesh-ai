"""Pixel-wise XGBoost water classifier on Sentinel-1 radar features.

Each pixel gets 7 features (raw VV and VH, local averages, local VH variation, VV-VH difference).
The model outputs a per-pixel water SCORE between 0 and 1. It is a ranking score, not a calibrated probability.

Trained and tuned only on the Sen1Floods11 India chips (north-east India, Sentinel-1, 10 m).
Models are saved in XGBoost's own JSON format (not pickle), so loading a file cannot run code.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ml.vision.baseline import box_mean
from ml.vision.metrics import confusion_matrix, iou_per_class, mean_iou, pixel_accuracy
from ml.vision.sen1floods11 import NUM_CLASSES

FEATURE_NAMES = ("vv", "vh", "vv_mean5", "vh_mean5", "vh_mean11", "vh_std5", "vv_minus_vh_mean5")


def _local_std(band: np.ndarray, k: int) -> np.ndarray:
    band = band.astype(np.float64)
    mean = box_mean(band, k).astype(np.float64)
    mean_sq = box_mean(band * band, k).astype(np.float64)
    return np.sqrt(np.maximum(mean_sq - mean * mean, 0.0)).astype(np.float32)


def pixel_features(image: np.ndarray) -> np.ndarray:
    """(2, H, W) radar chip in dB -> (H*W, 7) feature rows. NaN pixels stay NaN."""
    vv, vh = image[0], image[1]
    vv5, vh5, vh11 = box_mean(vv, 5), box_mean(vh, 5), box_mean(vh, 11)
    stack = np.stack([vv, vh, vv5, vh5, vh11, _local_std(vh, 5), vv5 - vh5], axis=-1)
    return stack.reshape(-1, len(FEATURE_NAMES)).astype(np.float32)


def sample_rows(features, targets, per_chip: int = 20000, seed: int = 0):
    """Pick up to `per_chip` usable pixels (target >= 0) from every training chip."""
    rng = np.random.default_rng(seed)
    xs, ys = [], []
    for feats, target in zip(features, targets):
        idx = np.flatnonzero(target >= 0)
        if idx.size > per_chip:
            idx = rng.choice(idx, per_chip, replace=False)
        xs.append(feats[idx])
        ys.append(target[idx])
    return np.concatenate(xs), np.concatenate(ys).astype(np.int8)


def make_model(max_depth: int, n_estimators: int, seed: int = 0):
    import xgboost as xgb

    return xgb.XGBClassifier(
        n_estimators=n_estimators, max_depth=max_depth, learning_rate=0.1, subsample=0.8,
        colsample_bytree=0.8, tree_method="hist", random_state=seed, eval_metric="logloss",
    )


def score_chips(model, features, targets):
    """Water score for every pixel of every chip: list of (score float32, target int16)."""
    return [(model.predict_proba(f)[:, 1].astype(np.float32), t) for f, t in zip(features, targets)]


def metrics_at(scored, threshold: float) -> dict:
    """Pooled metrics at a score threshold; pixels with target -1 are ignored."""
    total = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    per_chip = []
    for score, target in scored:
        cm = confusion_matrix((score >= threshold).astype(np.int16), target, NUM_CLASSES)
        total += cm
        per_chip.append(float(iou_per_class(cm)[1]))
    tp, fp, fn = total[1, 1], total[0, 1], total[1, 0]
    finite = [v for v in per_chip if not np.isnan(v)]
    return {
        "score_threshold": threshold,
        "pixels_scored": int(total.sum()),
        "iou_not_water": float(iou_per_class(total)[0]),
        "iou_water": float(iou_per_class(total)[1]),
        "mean_iou": float(mean_iou(total)),
        "precision_water": float(tp / (tp + fp)) if tp + fp else float("nan"),
        "recall_water": float(tp / (tp + fn)) if tp + fn else float("nan"),
        "pixel_accuracy": float(pixel_accuracy(total)),
        "per_chip_water_iou_min_median_max": [min(finite), float(np.median(finite)), max(finite)] if finite else None,
        "chips": len(per_chip),
        "chips_with_undefined_iou": len(per_chip) - len(finite),
    }


def sweep(train_feats, train_targets, valid_feats, valid_targets,
          depths=(3, 6), trees=(100, 300), thresholds=(0.3, 0.4, 0.5), per_chip=20000, seed=0):
    """Train one model per (depth, trees) on TRAIN pixels; score VALID at each threshold. Test is never touched."""
    X, y = sample_rows(train_feats, train_targets, per_chip, seed)
    rows, models = [], {}
    for depth in depths:
        for n_trees in trees:
            model = make_model(depth, n_trees, seed)
            model.fit(X, y)
            models[(depth, n_trees)] = model
            train_scored = score_chips(model, train_feats, train_targets)
            valid_scored = score_chips(model, valid_feats, valid_targets)
            for thr in thresholds:
                rows.append({"max_depth": depth, "n_estimators": n_trees, "threshold": thr,
                             "train": metrics_at(train_scored, thr), "valid": metrics_at(valid_scored, thr)})
    return rows, models


def predict_score_map(model, image: np.ndarray) -> np.ndarray:
    """(H, W) water score for one radar chip; NaN where the radar pixel is missing."""
    h, w = image.shape[1:]
    score = model.predict_proba(pixel_features(image))[:, 1].astype(np.float32).reshape(h, w)
    score[~np.isfinite(image).all(axis=0)] = np.nan
    return score


def save_model(model, model_path, meta: dict) -> None:
    """Write model JSON and a .meta.json next to it. Refuses to overwrite either."""
    model_path = Path(model_path)
    meta_path = model_path.with_suffix(".meta.json")
    for p in (model_path, meta_path):
        if p.exists():
            raise FileExistsError(f"refusing to overwrite {p}")
    model_path.parent.mkdir(parents=True, exist_ok=True)
    model.save_model(str(model_path))
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")


def load_model(model_path):
    import xgboost as xgb

    model = xgb.XGBClassifier()
    model.load_model(str(model_path))
    return model
