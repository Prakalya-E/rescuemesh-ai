"""Sen1Floods11 (Sentinel-1 radar) loading and preprocessing.

Verified against the real India chips (50 pairs):
  image: 2 bands (VV, VH) float32, dB, 512 x 512, some NaN pixels and a few extreme values
  label: int16, -1 = no data, 0 = not water, 1 = water

Only pure numpy is needed for everything except read_pair(), which imports tifffile lazily.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

CLASS_NAMES = ("not_water", "water")
NUM_CLASSES = 2
NO_DATA = -1
BANDS = ("VV", "VH")


def list_pairs(root, split: str) -> list[tuple[Path, Path]]:
    """Return (image, label) paths for a split ('train', 'valid' or 'test'); fail loudly on any mismatch."""
    root = Path(root)
    images = sorted((root / split / "images").glob("*_S1Hand.tif"))
    labels = {p.name: p for p in (root / split / "labels").glob("*_LabelHand.tif")}
    if not images:
        raise FileNotFoundError(f"no S1Hand images in {root / split / 'images'}")
    pairs, missing = [], []
    for image in images:
        label = labels.pop(image.name.replace("_S1Hand", "_LabelHand"), None)
        if label is None:
            missing.append(image.name)
        else:
            pairs.append((image, label))
    if missing or labels:
        raise ValueError(f"unpaired files in {split}: images without label={missing}, labels without image={sorted(labels)}")
    return pairs


def read_pair(image_path, label_path):
    """Read one chip. Returns image (2,H,W) float32, label (H,W) int16, and georeference info."""
    import tifffile  # lazy: not needed by the pure functions or their tests

    image = tifffile.imread(str(image_path)).astype(np.float32)
    label = tifffile.imread(str(label_path)).astype(np.int16)
    if image.ndim != 3 or image.shape[0] != len(BANDS):
        raise ValueError(f"{image_path}: expected {len(BANDS)} bands first, got shape {image.shape}")
    if label.shape != image.shape[1:]:
        raise ValueError(f"{label_path}: label shape {label.shape} does not match image {image.shape[1:]}")
    bad = set(np.unique(label).tolist()) - {NO_DATA, 0, 1}
    if bad:
        raise ValueError(f"{label_path}: unexpected label values {sorted(bad)}")
    return image, label, _read_geo(image_path, image.shape[1], image.shape[2])


def _read_geo(image_path, height: int, width: int):
    """Pixel size, corner and centre from the GeoTIFF tags, or None if the file carries no georeference."""
    import tifffile

    with tifffile.TiffFile(str(image_path)) as tf:
        tags = tf.pages[0].tags
        scale = tags.get(33550)   # ModelPixelScale
        tie = tags.get(33922)     # ModelTiepoint
        if scale is None or tie is None:
            return None
        # tag values must be read while the file is still open
        dx, dy = float(scale.value[0]), float(scale.value[1])
        lon0, lat0 = float(tie.value[3]), float(tie.value[4])
    return {"pixel_deg": (dx, dy), "origin_lon": lon0, "origin_lat": lat0,
            "centre_lat": lat0 - dy * height / 2.0, "centre_lon": lon0 + dx * width / 2.0}


def read_chip(image_path):
    """Read one radar chip without a label (the production path). Returns image (2,H,W) float32 and georeference or None.

    Raises ValueError if the file is not a 2-band TIFF; the caller decides how to report it."""
    import tifffile

    try:
        image = tifffile.imread(str(image_path))
    except Exception as exc:                     # corrupt or unreadable TIFF
        raise ValueError(f"could not read the TIFF: {type(exc).__name__}") from exc
    if image.size == 0:                          # tifffile returns an empty array for some damaged files
        raise ValueError("could not read the TIFF: the file is damaged or empty")
    if image.ndim != 3 or image.shape[0] != len(BANDS):
        raise ValueError(f"expected a {len(BANDS)}-band (VV, VH) TIFF, got array shape {tuple(image.shape)}")
    image = image.astype(np.float32)
    return image, _read_geo(image_path, image.shape[1], image.shape[2])


def valid_mask(image: np.ndarray, label: np.ndarray | None = None) -> np.ndarray:
    """True where the pixel can be used: every band finite, and (if given) the label is 0 or 1."""
    mask = np.isfinite(image).all(axis=0)
    if label is not None:
        mask &= (label == 0) | (label == 1)
    return mask


def masked_target(image: np.ndarray, label: np.ndarray) -> np.ndarray:
    """Label with -1 wherever the image has no valid pixel, so metrics ignore it."""
    return np.where(valid_mask(image), label, NO_DATA).astype(np.int16)


@dataclass
class Normalizer:
    """Per-band clip range and fill value learned from TRAINING images only."""
    lo: np.ndarray
    hi: np.ndarray
    median: np.ndarray

    @classmethod
    def fit(cls, images, low_pct: float = 0.5, high_pct: float = 99.5) -> "Normalizer":
        columns = [[] for _ in BANDS]
        for image in images:
            for band in range(len(BANDS)):
                values = image[band][np.isfinite(image[band])]
                columns[band].append(values[:: max(1, values.size // 50_000)])  # subsample: bounded memory
        pooled = [np.concatenate(c) for c in columns]
        return cls(
            lo=np.array([np.percentile(p, low_pct) for p in pooled], dtype=np.float32),
            hi=np.array([np.percentile(p, high_pct) for p in pooled], dtype=np.float32),
            median=np.array([np.median(p) for p in pooled], dtype=np.float32),
        )

    def transform(self, image: np.ndarray) -> np.ndarray:
        """Clip to the training range, scale to [0, 1], fill missing pixels with the training median."""
        out = np.empty_like(image, dtype=np.float32)
        for band in range(len(BANDS)):
            span = max(float(self.hi[band] - self.lo[band]), 1e-6)
            filled = np.where(np.isfinite(image[band]), image[band], self.median[band])
            out[band] = (np.clip(filled, self.lo[band], self.hi[band]) - self.lo[band]) / span
        return out


def pixel_area_m2(dx_deg: float, dy_deg: float, lat_deg: float) -> float:
    """Ground area of one pixel in a lat/lon grid at the given latitude (WGS84 series)."""
    phi = math.radians(lat_deg)
    m_per_deg_lat = 111132.954 - 559.822 * math.cos(2 * phi) + 1.175 * math.cos(4 * phi)
    m_per_deg_lon = 111412.84 * math.cos(phi) - 93.5 * math.cos(3 * phi) + 0.118 * math.cos(5 * phi)
    return abs(dx_deg * m_per_deg_lon) * abs(dy_deg * m_per_deg_lat)
