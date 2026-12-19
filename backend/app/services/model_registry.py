"""Register trained models (hash, features, metrics, provenance) so every score can be traced to a file."""
from datetime import datetime

from sqlalchemy import select
from sqlalchemy.orm import Session

from ..models_live import ModelVersion


def registered_versions(db: Session, hazard: str, kind: str = "ml") -> set[str]:
    return set(db.scalars(select(ModelVersion.version).where(ModelVersion.hazard == hazard, ModelVersion.kind == kind)))


def get_version(db: Session, hazard: str, version: str) -> ModelVersion | None:
    return db.scalar(select(ModelVersion).where(ModelVersion.hazard == hazard, ModelVersion.version == version))


def register(db: Session, *, hazard: str, version: str, kind: str, artifact_path: str | None = None,
             trained_at: datetime | None = None, metrics: dict | None = None, features: list | None = None,
             data_provenance: str = "", notes: str = ""):
    """Insert the model version unless that exact (hazard, version) is already registered. Returns (row, created)."""
    existing = get_version(db, hazard, version)
    if existing:
        return existing, False
    row = ModelVersion(hazard=hazard, version=version, kind=kind, artifact_path=artifact_path, trained_at=trained_at,
                       metrics=metrics, features=features, data_provenance=data_provenance, notes=notes)
    db.add(row)
    db.flush()
    return row, True
