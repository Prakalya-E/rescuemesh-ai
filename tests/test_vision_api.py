"""POST /images/{id}/analyze and friends. Needs tifffile (skipped where it is not installed)."""
import hashlib

import numpy as np
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

tifffile = pytest.importorskip("tifffile")

from backend.app import vision_service
from backend.app.config import settings
from backend.app.database import Base, get_db
from backend.app.main import app
from backend.app.models import AuditLog, ImageAnalysis, User
from backend.app.roles import AUDITOR, COORDINATOR, FIELD_WORKER, VIEWER
from backend.app.security import pwd
from ml.vision.analyze import outside_training_region
from ml.vision.sen1floods11 import read_chip

PASSWORD = "Test-pass-123"
PASSWORD_HASH = pwd.hash(PASSWORD)
DX = 8.983152841195215e-05


class StubModel:
    """Scores high where the 5x5-smoothed VH (feature column 3) is dark."""

    def predict_proba(self, X):
        p = 1.0 / (1.0 + np.exp((X[:, 3] + 18.0) / 2.0))
        return np.column_stack([1 - p, p])


def write_chip(path, lon=93.0, lat=26.6, geo=True, bands=2, dtype=np.float32, size=64, seed=0):
    rng = np.random.default_rng(seed)
    vh = np.full((size, size), -12.0)
    vh[:, : size // 3] = -25.0
    vh = vh + rng.normal(0, 1.0, vh.shape)
    data = np.stack([vh + 6.0, vh][:bands] + ([vh] if bands > 2 else [])).astype(dtype) if bands != 2 else np.stack([vh + 6.0, vh]).astype(dtype)
    extra = [(33550, "d", 3, (DX, DX, 0.0), True), (33922, "d", 6, (0, 0, 0, lon, lat, 0), True)] if geo else None
    tifffile.imwrite(path, data, extratags=extra)
    return path.read_bytes()


@pytest.fixture()
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "UPLOAD_DIR", str(tmp_path / "uploads"))
    monkeypatch.setattr(vision_service, "_bundles", {})
    stub = {"model": StubModel(), "name": "stub-model", "threshold": 0.5, "sha256": "ab" * 32, "meta": {}}
    monkeypatch.setattr(vision_service, "load_model_bundle", lambda path: stub)
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    Base.metadata.create_all(engine)
    Session = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)
    with Session() as db:
        for name, role in [("coord", COORDINATOR), ("field", FIELD_WORKER), ("viewer", VIEWER), ("audit", AUDITOR)]:
            db.add(User(username=name, password_hash=PASSWORD_HASH, role=role))
        db.commit()

    def _db():
        db = Session()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = _db
    yield TestClient(app), Session, tmp_path
    app.dependency_overrides.clear()


def hdr(client, username):
    r = client.post("/auth/login", data={"username": username, "password": PASSWORD})
    assert r.status_code == 200, r.text
    return {"Authorization": "Bearer " + r.json()["access_token"]}


def uploaded(client, tmp_path, who="field", **chip_kwargs):
    iid = client.post("/incidents", headers=hdr(client, who), json={"title": "t", "hazard": "flood"}).json()["id"]
    data = write_chip(tmp_path / "chip.tif", **chip_kwargs)
    r = client.post(f"/incidents/{iid}/images", headers=hdr(client, who), files={"file": ("chip.tif", data)})
    assert r.status_code == 201, r.text
    return r.json()["id"]


def analyze(client, image_id, who="field"):
    return client.post(f"/images/{image_id}/analyze", headers=hdr(client, who))


def test_analysis_returns_area_range_and_provenance_and_is_stored_and_audited(env):
    client, Session, tmp = env
    image_id = uploaded(client, tmp)
    r = analyze(client, image_id)
    assert r.status_code == 201, r.text
    out = r.json()
    res = out["result"]
    assert out["model_name"] == "stub-model" and out["model_sha256"] == "ab" * 32 and out["decision_threshold"] == 0.5
    assert res["water_pixels_low"] <= res["water_pixels"] <= res["water_pixels_high"]
    assert 0.5 < res["water_area_km2"] / (res["water_pixels"] * res["pixel_area_m2"] / 1e6) < 1.5
    assert res["usable_fraction"] == 1.0 and res["warnings"] == [] and res["limitations"]
    assert client.get(f"/analyses/{out['id']}", headers=hdr(client, "viewer")).json()["result"] == res
    assert [a["id"] for a in client.get(f"/images/{image_id}/analyses", headers=hdr(client, "viewer")).json()] == [out["id"]]
    with Session() as db:
        assert db.scalar(select(ImageAnalysis.id)) == out["id"]
        assert "image_analyzed" in [e.event for e in db.scalars(select(AuditLog))]


def test_repeat_analyses_are_kept_newest_first(env):
    client, _, tmp = env
    image_id = uploaded(client, tmp)
    first, second = analyze(client, image_id).json()["id"], analyze(client, image_id).json()["id"]
    ids = [a["id"] for a in client.get(f"/images/{image_id}/analyses", headers=hdr(client, "viewer")).json()]
    assert ids == [second, first]


def test_location_outside_the_training_region_is_flagged(env):
    client, _, tmp = env
    far = analyze(client, uploaded(client, tmp, lon=80.2, lat=13.0)).json()["result"]       # Chennai area
    assert any("outside the area the model was trained" in w for w in far["warnings"])
    near = analyze(client, uploaded(client, tmp, lon=93.0, lat=26.6, seed=5)).json()["result"]
    assert not any("outside the area" in w for w in near["warnings"])


def test_chip_without_georeference_gets_counts_but_no_areas_and_a_warning(env):
    client, _, tmp = env
    res = analyze(client, uploaded(client, tmp, geo=False)).json()["result"]
    assert res["water_pixels"] > 0 and res["water_area_km2"] is None
    assert any("georeference" in w for w in res["warnings"])


def test_permissions(env):
    client, _, tmp = env
    image_id = uploaded(client, tmp)
    assert analyze(client, image_id, who="viewer").status_code == 403
    assert analyze(client, image_id, who="audit").status_code == 403
    assert analyze(client, image_id, who="coord").status_code == 201
    for path in (f"/images/{image_id}/analyses", "/analyses/1"):
        assert client.get(path).status_code == 401
    assert client.post(f"/images/{image_id}/analyze").status_code == 401


def test_unknown_image_analysis_and_wrong_file_kinds(env):
    client, _, tmp = env
    assert analyze(client, 9999).status_code == 404
    assert client.get("/analyses/9999", headers=hdr(client, "viewer")).status_code == 404
    assert client.get("/images/9999/analyses", headers=hdr(client, "viewer")).status_code == 404
    iid = client.post("/incidents", headers=hdr(client, "field"), json={"title": "t", "hazard": "flood"}).json()["id"]
    png = client.post(f"/incidents/{iid}/images", headers=hdr(client, "field"),
                      files={"file": ("a.png", b"\x89PNG\r\n\x1a\n" + b"\x00" * 32)}).json()["id"]
    assert analyze(client, png).status_code == 415


def test_files_that_are_not_radar_chips_are_rejected_clearly(env):
    client, _, tmp = env
    three_bands = uploaded(client, tmp, bands=3)
    r = analyze(client, three_bands)
    assert r.status_code == 422 and "2-band" in r.json()["detail"]
    photo_like = uploaded(client, tmp, dtype=np.uint8, seed=2)
    assert analyze(client, photo_like).status_code == 422
    corrupt_id = uploaded(client, tmp, seed=3)
    for p in (tmp / "uploads").iterdir():                       # overwrite one stored file with TIFF-magic garbage
        if p.name.endswith(".tif"):
            p.write_bytes(b"II*\x00" + b"\xff" * 200)
    assert analyze(client, corrupt_id).status_code == 422


def test_mostly_empty_chip_is_rejected(env):
    client, _, tmp = env
    iid = client.post("/incidents", headers=hdr(client, "field"), json={"title": "t", "hazard": "flood"}).json()["id"]
    data = np.full((2, 64, 64), np.nan, dtype=np.float32)
    data[:, :10, :10] = -12.0
    tifffile.imwrite(tmp / "e.tif", data)
    image_id = client.post(f"/incidents/{iid}/images", headers=hdr(client, "field"),
                           files={"file": ("e.tif", (tmp / "e.tif").read_bytes())}).json()["id"]
    r = analyze(client, image_id)
    assert r.status_code == 422 and "radar data" in r.json()["detail"]


def test_missing_model_is_a_503_not_a_crash(env, monkeypatch):
    client, _, tmp = env
    image_id = uploaded(client, tmp)
    monkeypatch.undo()                                          # drop the stub; use the real loader with a bad path
    monkeypatch.setattr(settings, "UPLOAD_DIR", str(tmp / "uploads"))
    monkeypatch.setattr(settings, "VISION_MODEL_PATH", str(tmp / "no-such-model.json"))
    monkeypatch.setattr(vision_service, "_bundles", {})
    r = analyze(client, image_id)
    assert r.status_code == 503 and "not installed" in r.json()["detail"]


def test_missing_stored_file_is_a_404(env):
    client, _, tmp = env
    image_id = uploaded(client, tmp)
    for p in (tmp / "uploads").iterdir():
        p.unlink()
    assert analyze(client, image_id).status_code == 404


def test_real_saved_model_end_to_end(env, monkeypatch):
    """No stub: train a tiny real model, save it the way run_pixel_classifier does, and analyze through the API."""
    pytest.importorskip("xgboost")
    from ml.vision import pixel_classifier as pc
    from ml.vision.sen1floods11 import masked_target

    client, _, tmp = env
    chips = []
    for seed in range(3):
        rng = np.random.default_rng(seed)
        label = np.zeros((64, 64), dtype=np.int16)
        label[:, :21] = 1
        vh = np.where(label == 1, -25.0, -12.0) + rng.normal(0, 2.0, label.shape)
        chips.append((np.stack([vh + 6.0, vh]).astype(np.float32), label))
    feats = [pc.pixel_features(i) for i, _ in chips]
    targets = [masked_target(i, l).ravel() for i, l in chips]
    X, y = pc.sample_rows(feats, targets, per_chip=3000)
    model = pc.make_model(3, 30)
    model.fit(X, y)
    model_path = tmp / "m" / "test_model.json"
    pc.save_model(model, model_path, {"name": "test-model", "hyperparameters": {"threshold": 0.4}})

    monkeypatch.undo()
    monkeypatch.setattr(settings, "UPLOAD_DIR", str(tmp / "uploads"))
    monkeypatch.setattr(settings, "VISION_MODEL_PATH", str(model_path))
    monkeypatch.setattr(vision_service, "_bundles", {})
    image_id = uploaded(client, tmp)
    out = analyze(client, image_id).json()
    assert out["model_name"] == "test-model" and out["model_sha256"] == hashlib.sha256(model_path.read_bytes()).hexdigest()
    assert out["decision_threshold"] == 0.4
    truth_fraction = 21 / 64
    assert abs(out["result"]["water_fraction_of_usable"] - truth_fraction) < 0.1


# ---------- pure helpers ----------
def test_read_chip_returns_geo_with_centre_and_rejects_wrong_shapes(tmp_path):
    write_chip(tmp_path / "a.tif", lon=93.0, lat=26.6, size=64)
    image, geo = read_chip(tmp_path / "a.tif")
    assert image.shape == (2, 64, 64) and geo["centre_lon"] == pytest.approx(93.0 + DX * 32) and geo["centre_lat"] == pytest.approx(26.6 - DX * 32)
    write_chip(tmp_path / "b.tif", geo=False)
    assert read_chip(tmp_path / "b.tif")[1] is None
    write_chip(tmp_path / "c.tif", bands=3)
    with pytest.raises(ValueError, match="2-band"):
        read_chip(tmp_path / "c.tif")
    (tmp_path / "d.tif").write_bytes(b"II*\x00" + b"\xff" * 50)
    with pytest.raises(ValueError, match="could not read"):
        read_chip(tmp_path / "d.tif")


def test_training_region_check():
    inside = {"centre_lat": 26.5, "centre_lon": 93.0}
    assert outside_training_region(inside) is False
    assert outside_training_region({"centre_lat": 26.5, "centre_lon": 93.3}) is False
    assert outside_training_region({"centre_lat": 13.0, "centre_lon": 80.2}) is True
    assert outside_training_region({"centre_lat": 26.5, "centre_lon": 80.0}) is True
    assert outside_training_region(None) is None
