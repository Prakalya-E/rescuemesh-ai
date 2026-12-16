"""Analyze one Sentinel-1 radar chip: validate it, score water, and report area with an uncertainty range.

The model score is a ranking score, NOT a calibrated probability. The area range comes from moving the
decision threshold by +/- `uncertain_margin`; it shows how sensitive the area is to that choice. It is not a
statistical confidence interval.
"""
from __future__ import annotations

import numpy as np

from ml.vision.pixel_classifier import predict_score_map
from ml.vision.sen1floods11 import pixel_area_m2

LIMITATIONS = (
    "Trained and checked only on 50 Sentinel-1 chips from one north-east India region (about 25.7-27.3 N, 92.4-93.9 E); "
    "behaviour elsewhere is untested.",
    "Radar water mapping can confuse water with other smooth or shadowed surfaces and can miss flooding under vegetation or in cities.",
    "The score is not a calibrated probability, and this is decision support, not an official flood map or warning.",
)


# Bounding box of the 50 chips the model was trained and checked on (centres, from their GeoTIFF tags).
TRAINING_REGION = {"lat": (25.7, 27.3), "lon": (92.4, 93.9)}


def outside_training_region(geo, margin_deg: float = 0.5):
    """True/False for 'chip centre is farther than margin_deg from the training region'; None if there is no georeference."""
    if not geo or "centre_lon" not in geo or "centre_lat" not in geo:
        return None
    lat, lon = geo["centre_lat"], geo["centre_lon"]
    (lat0, lat1), (lon0, lon1) = TRAINING_REGION["lat"], TRAINING_REGION["lon"]
    return not (lat0 - margin_deg <= lat <= lat1 + margin_deg and lon0 - margin_deg <= lon <= lon1 + margin_deg)


def validate_radar_chip(image, min_usable_fraction: float = 0.5) -> np.ndarray:
    """Return the chip as float32 (2, H, W) or raise ValueError saying why it cannot be analysed.

    The plausible-range checks (VV median -30..5 dB, VH median -40..0 dB) are judgement calls based on the
    Sen1Floods11 chips (mean VV about -10 dB, mean VH about -16 dB); they exist to reject ordinary photos and
    8-bit images, not to certify radar quality.
    """
    a = np.asarray(image)
    if a.ndim != 3 or a.shape[0] != 2:
        raise ValueError(f"expected a 2-band (VV, VH) array shaped (2, H, W), got shape {a.shape}")
    if not np.issubdtype(a.dtype, np.floating):
        raise ValueError(f"expected floating-point dB values, got dtype {a.dtype}")
    if min(a.shape[1:]) < 16:
        raise ValueError(f"chip too small: {a.shape[1:]}")
    a = a.astype(np.float32)
    finite = np.isfinite(a).all(axis=0)
    if finite.mean() < min_usable_fraction:
        raise ValueError(f"only {finite.mean():.0%} of the chip has radar data (minimum {min_usable_fraction:.0%})")
    vv_med, vh_med = float(np.median(a[0][finite])), float(np.median(a[1][finite]))
    if not (-30.0 <= vv_med <= 5.0 and -40.0 <= vh_med <= 0.0):
        raise ValueError(f"values do not look like Sentinel-1 backscatter in dB (median VV {vv_med:.1f}, VH {vh_med:.1f})")
    return a


def analyze_chip(model, image, geo=None, *, threshold: float, uncertain_margin: float = 0.15, model_info: dict | None = None):
    """Returns (summary dict, score map). `geo` is the dict from read_pair (None -> no areas are computed)."""
    image = validate_radar_chip(image)
    score = predict_score_map(model, image)
    usable = np.isfinite(score)
    n_usable = int(usable.sum())
    s = score[usable]
    best = int((s >= threshold).sum())
    low = int((s >= threshold + uncertain_margin).sum())
    high = int((s >= threshold - uncertain_margin).sum())

    warnings = []
    coverage = n_usable / score.size
    if coverage < 0.8:
        warnings.append(f"{1 - coverage:.0%} of the chip has no radar data and is not analysed.")
    area_px = None
    if geo is None:
        warnings.append("No georeference was supplied, so areas in square kilometres are not computed.")
    else:
        dx, dy = geo["pixel_deg"]
        area_px = pixel_area_m2(dx, dy, geo["centre_lat"])

    def km2(px):
        return None if area_px is None else round(px * area_px / 1e6, 4)

    summary = {
        "chip_pixels": int(score.size),
        "usable_pixels": n_usable,
        "usable_fraction": round(coverage, 4),
        "pixel_area_m2": None if area_px is None else round(area_px, 2),
        "water_pixels": best,
        "water_fraction_of_usable": round(best / n_usable, 4) if n_usable else None,
        "water_pixels_low": low,
        "water_pixels_high": high,
        "water_area_km2": km2(best),
        "water_area_km2_low": km2(low),
        "water_area_km2_high": km2(high),
        "decision_threshold": threshold,
        "uncertain_margin": uncertain_margin,
        "model": model_info or {},
        "warnings": warnings,
        "limitations": list(LIMITATIONS),
    }
    return summary, score
