"""Loading trained model files.

SECURITY: joblib files are Python pickles, and loading one can run code. Load only files you trained yourself,
and pass `expected_sha256` (the hash recorded when you registered the file) so a swapped file is refused BEFORE
anything is unpickled.
"""
import hashlib
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Artifact:
    hazard: str
    path: Path
    sha256: str
    model: object
    features: tuple

    @property
    def version(self) -> str:
        return self.sha256[:12]


def file_sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_artifact(path, hazard: str, expected_sha256: str | None = None, allowed_root=None) -> Artifact:
    path = Path(path).resolve()
    if allowed_root is not None and not path.is_relative_to(Path(allowed_root).resolve()):
        raise ValueError(f"{path} is outside the allowed model folder {allowed_root}")
    if not path.is_file():
        raise FileNotFoundError(path)
    sha = file_sha256(path)
    if expected_sha256 and not (sha == expected_sha256 or (len(expected_sha256) < 64 and sha.startswith(expected_sha256))):
        raise ValueError(f"{path.name} does not match the registered hash (file {sha[:12]}, expected {expected_sha256[:12]})")

    import joblib
    obj = joblib.load(path)
    if not isinstance(obj, dict) or not {"model", "features"} <= set(obj):
        raise ValueError(f"{path.name}: expected a dict with 'model' and 'features'")
    model, features = obj["model"], obj["features"]
    if not hasattr(model, "predict_proba"):
        raise ValueError(f"{path.name}: model has no predict_proba")
    if not features or not all(isinstance(f, str) for f in features):
        raise ValueError(f"{path.name}: 'features' must be a non-empty list of names")
    n_in = getattr(model, "n_features_in_", len(features))
    if n_in != len(features):
        raise ValueError(f"{path.name}: model expects {n_in} features but {len(features)} are listed")
    return Artifact(hazard=hazard, path=path, sha256=sha, model=model, features=tuple(features))
