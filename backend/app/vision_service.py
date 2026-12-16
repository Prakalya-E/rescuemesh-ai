"""Loads the trained water model once and runs the analysis. Heavy libraries are imported only when needed,
so the API starts (and every other endpoint works) even where they are not installed."""
import hashlib
import json
import threading
from pathlib import Path


class VisionUnavailable(RuntimeError):
    """The model files or the libraries needed to run them are missing."""


_lock = threading.Lock()
_bundles: dict = {}


def load_model_bundle(model_path: str) -> dict:
    with _lock:
        if model_path in _bundles:
            return _bundles[model_path]
        path = Path(model_path)
        meta_path = path.with_suffix(".meta.json")
        if not path.is_file() or not meta_path.is_file():
            raise VisionUnavailable("The vision model is not installed on this server")
        try:
            from ml.vision.pixel_classifier import load_model
            import tifffile  # noqa: F401  (checked here so the failure is reported once, clearly)
        except ImportError as exc:
            raise VisionUnavailable(f"Vision libraries are not installed on this server ({exc.name})") from exc
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        bundle = {
            "model": load_model(path),
            "name": meta.get("name", path.stem),
            "threshold": float(meta["hyperparameters"]["threshold"]),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "meta": meta,
        }
        _bundles[model_path] = bundle
        return bundle


def analyze_stored_image(image_path, bundle: dict, margin: float) -> dict:
    """Raises ValueError (with a message safe to show) if the file cannot be analysed as a radar chip."""
    from ml.vision.analyze import analyze_chip, outside_training_region
    from ml.vision.sen1floods11 import read_chip

    image, geo = read_chip(image_path)
    summary, _ = analyze_chip(
        bundle["model"], image, geo, threshold=bundle["threshold"], uncertain_margin=margin,
        model_info={"name": bundle["name"], "sha256_prefix": bundle["sha256"][:12]},
    )
    if outside_training_region(geo):
        summary["warnings"].append(
            "This location is outside the area the model was trained and checked on (north-east India, about "
            "25.7-27.3 N, 92.4-93.9 E). Treat the result as unvalidated."
        )
    return summary
