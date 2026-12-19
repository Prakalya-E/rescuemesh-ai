"""Flood risk endpoint: registry gate, stale handling, persistence of assessments. Synthetic project files."""
import joblib
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, func, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

pytest.importorskip("xgboost")

from backend.app.database import Base, get_db
from backend.app.main import app
from backend.app.models import User
from backend.app.models_live import ModelVersion, RiskAssessment
from backend.app.roles import VIEWER
from backend.app.security import pwd
from backend.app.services import ml_risk
from ml.inference.artifacts import file_sha256
from ml_fixtures import districts_frame, inventory_frame, train_tiny_model, weather_frame

PASSWORD = "Test-pass-123"


@pytest.fixture()
def env(tmp_path, monkeypatch):
    train_tiny_model(tmp_path / "flood_xgb.joblib")
    weather_frame().to_csv(tmp_path / "weather.csv", index=False)
    d = districts_frame()
    d.assign(risk_score=0.0, risk_level="low", as_of="2021-04-29").to_csv(tmp_path / "flood_district.csv", index=False)
    inventory_frame().to_csv(tmp_path / "inventory.csv", index=False)
    monkeypatch.setattr(ml_risk, "MODEL_PATH", tmp_path / "flood_xgb.joblib")
    monkeypatch.setattr(ml_risk, "DISTRICTS_CSV", tmp_path / "flood_district.csv")
    monkeypatch.setattr(ml_risk, "INVENTORY_CSV", tmp_path / "inventory.csv")
    monkeypatch.setattr(ml_risk, "WEATHER_CSV", tmp_path / "weather.csv")
    monkeypatch.setattr(ml_risk, "WEATHER_CACHE", tmp_path / "cache" / "flood_rain.npz")
    ml_risk.reset_engine()

    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    Base.metadata.create_all(engine)
    Session = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)
    with Session() as db:
        db.add(User(username="viewer", password_hash=pwd.hash(PASSWORD), role=VIEWER))
        db.commit()

    def _db():
        db = Session()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = _db
    client = TestClient(app)
    client.headers["Authorization"] = "Bearer " + client.post("/auth/login", data={"username": "viewer", "password": PASSWORD}).json()["access_token"]
    yield client, Session, tmp_path
    app.dependency_overrides.clear()
    ml_risk.reset_engine()


def register(Session, path):
    with Session() as db:
        mv = ModelVersion(hazard="flood", version=file_sha256(path)[:12], kind="ml", artifact_path="models/flood_xgb.joblib")
        db.add(mv)
        db.commit()
        return mv.version


def test_unregistered_model_is_refused_without_loading_it(env, monkeypatch):
    client, _, _ = env
    monkeypatch.setattr(joblib, "load", lambda *a, **k: pytest.fail("loaded an unregistered model file"))
    r = client.post("/risk/ml/flood", json={"district": "Beta"})
    assert r.status_code == 409 and "not registered" in r.json()["detail"]


def test_registered_model_returns_a_traceable_stale_flagged_assessment(env):
    client, Session, tmp = env
    version = register(Session, tmp / "flood_xgb.joblib")
    r = client.post("/risk/ml/flood", json={"district": "beta", "state": "state one"})
    assert r.status_code == 200, r.text
    out = r.json()
    assert out["district"] == "Beta" and out["model"]["version"] == version and out["score_type"] == "relative_ranking_not_probability"
    assert 0 <= out["risk_score"] <= 1 and out["risk_level"] in {"low", "medium", "high", "severe"}
    assert out["weather_date_used"] == "2021-04-29" and out["stale"] is True and out["age_days"] > 365
    assert any("ends on 2021-04-29" in e for e in out["evidence"]) and out["limitations"]
    assert set(out["features"]) == {"rain1", "rain3", "rain7", "rain14", "rain30", "hist", "lat", "lon", "msin", "mcos"}
    assert out["features"]["hist"] == 1.0 and 1 <= out["rank"] <= out["of"] == 4


def test_requesting_the_last_weather_day_is_not_stale(env):
    client, Session, tmp = env
    register(Session, tmp / "flood_xgb.joblib")
    out = client.post("/risk/ml/flood", json={"district": "Gamma", "as_of": "2021-04-29"}).json()
    assert out["stale"] is False and out["age_days"] == 0
    earlier = client.post("/risk/ml/flood", json={"district": "Gamma", "as_of": "2021-04-01"}).json()
    assert earlier["weather_date_used"] == "2021-04-01" and earlier["features"]["rain30"] != out["features"]["rain30"]


def test_each_assessment_is_saved_once_per_model_district_and_weather_day(env):
    client, Session, tmp = env
    register(Session, tmp / "flood_xgb.joblib")
    first = client.post("/risk/ml/flood", json={"district": "Beta"}).json()
    again = client.post("/risk/ml/flood", json={"district": "Beta"}).json()
    other_day = client.post("/risk/ml/flood", json={"district": "Beta", "as_of": "2021-04-10"}).json()
    assert first["assessment_id"] == again["assessment_id"] != other_day["assessment_id"]
    with Session() as db:
        assert db.scalar(select(func.count()).select_from(RiskAssessment)) == 2
        row = db.get(RiskAssessment, first["assessment_id"])
        assert row.method == "ml" and row.model_version_id is not None and row.inputs["weather_date"] == "2021-04-29"


def test_ambiguous_unknown_and_early_requests(env):
    client, Session, tmp = env
    register(Session, tmp / "flood_xgb.joblib")
    amb = client.post("/risk/ml/flood", json={"district": "Alpha"})
    assert amb.status_code == 400 and "State One" in amb.json()["detail"] and "State Three" in amb.json()["detail"]
    assert client.post("/risk/ml/flood", json={"district": "Alpha", "state": "State Three"}).status_code == 200
    assert client.post("/risk/ml/flood", json={"district": "Nowhere"}).status_code == 404
    assert client.post("/risk/ml/flood", json={"district": "Beta", "as_of": "2019-01-01"}).status_code == 422
    assert client.post("/risk/ml/flood", json={"district": ""}).status_code == 422
    assert client.post("/risk/ml/flood", json={"district": "Beta", "as_of": "not-a-date"}).status_code == 422


def test_missing_data_files_are_a_503_not_a_crash(env, monkeypatch):
    client, Session, tmp = env
    register(Session, tmp / "flood_xgb.joblib")
    monkeypatch.setattr(ml_risk, "INVENTORY_CSV", tmp / "gone.csv")
    ml_risk.reset_engine()
    r = client.post("/risk/ml/flood", json={"district": "Beta"})
    assert r.status_code == 503 and "gone.csv" in r.json()["detail"]


def test_replaced_model_file_is_refused_until_it_is_registered_again(env):
    client, Session, tmp = env
    register(Session, tmp / "flood_xgb.joblib")
    assert client.post("/risk/ml/flood", json={"district": "Beta"}).status_code == 200
    train_tiny_model(tmp / "flood_xgb.joblib", seed=99)               # a different file under the same name
    ml_risk.reset_engine()
    assert client.post("/risk/ml/flood", json={"district": "Beta"}).status_code == 409


def test_weather_cache_is_written_and_reused(env, monkeypatch):
    client, Session, tmp = env
    register(Session, tmp / "flood_xgb.joblib")
    client.post("/risk/ml/flood", json={"district": "Beta"})
    assert (tmp / "cache" / "flood_rain.npz").is_file()
    (tmp / "weather.csv").unlink()                                    # the cache alone must be enough now
    ml_risk.reset_engine()
    assert client.post("/risk/ml/flood", json={"district": "Beta"}).status_code == 200


def test_requires_login():
    assert TestClient(app).post("/risk/ml/flood", json={"district": "Beta"}).status_code == 401
