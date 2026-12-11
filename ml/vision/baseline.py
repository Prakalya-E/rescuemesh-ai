"""Simple radar water threshold: water is dark in Sentinel-1, so predict water where VH < threshold.

The threshold is fitted on TRAINING pixels only. This is the floor any trained model must beat.
"""
from __future__ import annotations

import numpy as np

from ml.vision.metrics import confusion_matrix, iou_per_class, mean_iou, pixel_accuracy
from ml.vision.sen1floods11 import NUM_CLASSES, masked_target

VH_BAND = 1
EDGES = np.arange(-60.0, 20.0 + 0.25, 0.25)   # dB bins; thresholds are searched at bin edges


def _window_sums(a: np.ndarray, k: int) -> np.ndarray:
    """Sum over every k x k window (zero padding at the edges), via a summed-area table."""
    r = k // 2
    c = np.cumsum(np.cumsum(np.pad(a, r), axis=0), axis=1)
    c = np.pad(c, ((1, 0), (1, 0)))
    h, w = a.shape
    return c[k:k + h, k:k + w] - c[:h, k:k + w] - c[k:k + h, :w] + c[:h, :w]


def box_mean(band: np.ndarray, k: int) -> np.ndarray:
    """k x k moving average that ignores NaN pixels; pixels that were NaN stay NaN."""
    band = band.astype(np.float64)
    valid = np.isfinite(band)
    total = _window_sums(np.where(valid, band, 0.0), k)
    count = _window_sums(valid.astype(np.float64), k)
    out = np.where(count > 0, total / np.maximum(count, 1.0), np.nan)
    out[~valid] = np.nan
    return out.astype(np.float32)


def vh_feature(image: np.ndarray, k: int = 1, domain: str = "db") -> np.ndarray:
    """VH in dB, optionally smoothed with a k x k window to reduce radar speckle.

    domain="db": average the dB values. domain="linear": average power (10**(dB/10)), then convert back.
    k=1, domain="db" returns the raw band unchanged.
    """
    if k < 1 or k % 2 == 0:
        raise ValueError(f"k must be a positive odd number, got {k}")
    if domain not in ("db", "linear"):
        raise ValueError(f"domain must be 'db' or 'linear', got {domain!r}")
    vh = image[VH_BAND]
    if k == 1 and domain == "db":
        return vh
    if domain == "linear":
        power = np.power(10.0, vh.astype(np.float64) / 10.0)
        return (10.0 * np.log10(box_mean(power, k).astype(np.float64))).astype(np.float32) if k > 1 else vh
    return box_mean(vh, k)


def fit_vh_threshold(chips, k: int = 1, domain: str = "db") -> tuple[float, float]:
    """chips: iterable of (image, label). Returns (threshold_dB, water IoU on the fitting data)."""
    water = np.zeros(len(EDGES) - 1, dtype=np.int64)
    land = np.zeros_like(water)
    for image, label in chips:
        target = masked_target(image, label)
        vh = np.clip(vh_feature(image, k, domain), EDGES[0], EDGES[-1] - 1e-6)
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


def predict(image: np.ndarray, threshold_db: float, k: int = 1, domain: str = "db") -> np.ndarray:
    """1 = water, 0 = not water. NaN pixels come out as 0; the caller masks them with masked_target()."""
    return (np.nan_to_num(vh_feature(image, k, domain), nan=np.inf) < threshold_db).astype(np.int16)


def evaluate(chips, threshold_db: float, k: int = 1, domain: str = "db") -> dict:
    """Pooled metrics over all chips plus the per-chip water-IoU spread (NaN-safe)."""
    total = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    per_chip = []
    for image, label in chips:
        target = masked_target(image, label)
        cm = confusion_matrix(predict(image, threshold_db, k, domain), target, NUM_CLASSES)
        total += cm
        per_chip.append(float(iou_per_class(cm)[1]))
    tp, fp, fn = total[1, 1], total[0, 1], total[1, 0]
    finite = [v for v in per_chip if not np.isnan(v)]
    return {
        "threshold_db": round(threshold_db, 3),
        "smoothing_window": k,
        "smoothing_domain": domain,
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


def sweep(train, valid, ks=(1, 3, 5, 7, 9, 11), domains=("db", "linear")) -> list[dict]:
    """Fit a threshold on TRAIN for every (k, domain); score each on VALID. Test is never touched here."""
    rows = []
    for domain in domains:
        for k in ks:
            threshold, fit_iou = fit_vh_threshold(train, k, domain)
            rows.append({"k": k, "domain": domain, "train_water_iou_at_fit": fit_iou,
                         "valid": evaluate(valid, threshold, k, domain)})
    return rows
