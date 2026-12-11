"""Simple radar water threshold: water is dark in Sentinel-1, so predict water where VH < threshold.

The threshold is fitted on TRAINING pixels only. This is the floor any trained model must beat.
"""
from __future__ import annotations

import numpy as np

from ml.vision.metrics import confusion_matrix, iou_per_class, mean_iou, pixel_accuracy
from ml.vision.sen1floods11 import NUM_CLASSES, masked_target

VH_BAND = 1
EDGES = np.arange(-60.0, 20.0 + 0.25, 0.25)   # dB bins; thresholds are searched at bin edges


def fit_vh_threshold(chips) -> tuple[float, float]:
    """chips: iterable of (image, label). Returns (threshold_dB, water IoU on the fitting data)."""
    water = np.zeros(len(EDGES) - 1, dtype=np.int64)
    land = np.zeros_like(water)
    for image, label in chips:
        target = masked_target(image, label)
        vh = np.clip(image[VH_BAND], EDGES[0], EDGES[-1] - 1e-6)
        keep = target >= 0
        water += np.histogram(vh[keep & (target == 1)], bins=EDGES)[0]
        land += np.histogram(vh[keep & (target == 0)], bins=EDGES)[0]
    tp = np.cumsum(water)            # predicted water when VH < upper edge of bin i
    fp = np.cumsum(land)
    fn = water.sum() - tp
    union = tp + fp + fn
    iou = np.where(union > 0, tp / np.maximum(union, 1), 0.0)
    best = int(np.argmax(iou))
    return float(EDGES[best + 1]), float(iou[best])


def predict(image: np.ndarray, threshold_db: float) -> np.ndarray:
    """1 = water, 0 = not water. NaN pixels come out as 0; the caller masks them with masked_target()."""
    return (np.nan_to_num(image[VH_BAND], nan=np.inf) < threshold_db).astype(np.int16)


def evaluate(chips, threshold_db: float) -> dict:
    """Pooled metrics over all chips plus the per-chip water-IoU spread (NaN-safe)."""
    total = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    per_chip = []
    for image, label in chips:
        target = masked_target(image, label)
        cm = confusion_matrix(predict(image, threshold_db), target, NUM_CLASSES)
        total += cm
        per_chip.append(float(iou_per_class(cm)[1]))
    tp, fp, fn = total[1, 1], total[0, 1], total[1, 0]
    finite = [v for v in per_chip if not np.isnan(v)]
    return {
        "threshold_db": round(threshold_db, 3),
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
