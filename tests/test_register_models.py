import json

import pytest
from sqlalchemy import create_engine, func, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

pytest.importorskip("xgboost")

from backend.app.database import Base
from backend.app.models_live import ModelVersion
from scripts import register_models
from ml_fixtures import FEATURES, train_tiny_model


@pytest.fixture()
def project(tmp_path):
    (tmp_path / "models").mkdir()
    (tmp_path / "ml").mkdir()
    (tmp_path / "data/processed/hazards").mkdir(parents=True)
    train_tiny_model(tmp_path / "models/flood_xgb.joblib")
    (tmp_path / "ml/risk_flood.py").write_text("# training script\n")
    (tmp_path / "ml/hazard_cyclone.py").write_text("# rule script\n")
    (tmp_path / "data/processed/hazards/flood_metrics.json").write_text(json.dumps({"roc_auc": 0.9}))
    return tmp_path


@pytest.fixture()
def db():
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    Base.metadata.create_all(engine)
    with sessionmaker(bind=engine, expire_on_commit=False)() as session:
        yield session


def test_plan_lists_what_exists_and_skips_what_does_not(project):
    rows = {r["hazard"]: r for r in register_models.plan(project)}
    assert rows["flood"]["status"] == "ready" and len(rows["flood"]["version"]) == 12 and rows["flood"]["metrics"] == {"roc_auc": 0.9}
    assert rows["cyclone"]["kind"] == "rule_based" and rows["cyclone"]["status"] == "ready"
    assert rows["wildfire"]["status"].startswith("skipped") and rows["earthquake"]["status"].startswith("skipped")
    assert "risk_flood.py" in rows["flood"]["data_provenance"] and "(MISSING)" in rows["flood"]["data_provenance"]


def test_dry_run_loads_nothing_and_writes_nothing(project, capsys, monkeypatch):
    import joblib
    monkeypatch.setattr(joblib, "load", lambda *a, **k: pytest.fail("a dry run must not unpickle model files"))
    assert register_models.main(["--root", str(project)]) == 0
    assert "Dry run only" in capsys.readouterr().out


def test_apply_registers_once_with_features_and_provenance(project, db):
    rows = register_models.plan(project)
    first = register_models.apply(db, project, rows)
    second = register_models.apply(db, project, rows)
    assert any("REGISTERED" in line and "flood" in line for line in first)
    assert all("already registered" in line for line in second if "version" in line)
    assert db.scalar(select(func.count()).select_from(ModelVersion)) == 2
    flood = db.scalar(select(ModelVersion).where(ModelVersion.hazard == "flood"))
    assert flood.kind == "ml" and flood.features == FEATURES and flood.metrics == {"roc_auc": 0.9} and flood.artifact_path == "models/flood_xgb.joblib"
    rule = db.scalar(select(ModelVersion).where(ModelVersion.hazard == "cyclone"))
    assert rule.kind == "rule_based" and rule.artifact_path is None and rule.features is None


def test_changed_model_file_gets_a_new_version_and_keeps_the_old_one(project, db):
    register_models.apply(db, project, register_models.plan(project))
    train_tiny_model(project / "models/flood_xgb.joblib", seed=5)
    register_models.apply(db, project, register_models.plan(project))
    versions = list(db.scalars(select(ModelVersion.version).where(ModelVersion.hazard == "flood")))
    assert len(versions) == 2 and len(set(versions)) == 2
