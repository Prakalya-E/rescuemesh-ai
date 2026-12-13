"""User management, incidents, reports, image upload, schemas. SQLite in memory; uploads go to a temp folder."""
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from backend.app.config import settings
from backend.app.database import Base, get_db
from backend.app.main import app
from backend.app.models import AuditLog, ImageAsset, User
from backend.app.roles import AUDITOR, COORDINATOR, FIELD_WORKER, VIEWER
from backend.app.security import pwd

PASSWORD = "Test-pass-123"
PASSWORD_HASH = pwd.hash(PASSWORD)
TIFF = b"II*\x00" + b"\x08\x00\x00\x00" + b"\x00" * 64
PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 32
INCIDENT = {"title": "River breach near Silchar", "hazard": "flood", "district": "Cachar", "state": "Assam",
            "latitude": 24.83, "longitude": 92.78}


@pytest.fixture()
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "UPLOAD_DIR", str(tmp_path / "uploads"))
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    Base.metadata.create_all(engine)
    Session = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)
    with Session() as db:
        for name, role in [("coord", COORDINATOR), ("coord2", COORDINATOR), ("field", FIELD_WORKER),
                           ("viewer", VIEWER), ("audit", AUDITOR)]:
            db.add(User(username=name, password_hash=PASSWORD_HASH, role=role))
        db.commit()

    def _db():
        db = Session()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = _db
    yield TestClient(app), Session, tmp_path / "uploads"
    app.dependency_overrides.clear()


def hdr(client, username, password=PASSWORD):
    r = client.post("/auth/login", data={"username": username, "password": password})
    assert r.status_code == 200, r.text
    return {"Authorization": "Bearer " + r.json()["access_token"]}


def new_incident(client, who="field", **over):
    r = client.post("/incidents", headers=hdr(client, who), json={**INCIDENT, **over})
    assert r.status_code == 201, r.text
    return r.json()["id"]


def upload(client, iid, data=TIFF, name="chip.tif", who="field"):
    return client.post(f"/incidents/{iid}/images", headers=hdr(client, who), files={"file": (name, data)})


# ---------------- users ----------------
def test_coordinator_creates_a_user_who_can_log_in_and_no_hash_is_returned(env):
    client, _, _ = env
    r = client.post("/users", headers=hdr(client, "coord"),
                    json={"username": "new.viewer", "password": "A-good-password-1", "role": "viewer"})
    assert r.status_code == 201 and "password" not in r.text and r.json()["is_active"] is True
    assert client.post("/auth/login", data={"username": "new.viewer", "password": "A-good-password-1"}).status_code == 200


@pytest.mark.parametrize("bad", [
    {"username": "Bad Name", "password": "A-good-password-1", "role": "viewer"},
    {"username": "ok-name", "password": "short", "role": "viewer"},
    {"username": "ok-name", "password": "A-good-password-1", "role": "admin"},
    {"username": "ok-name", "password": "é" * 40, "role": "viewer"},       # 80 bytes: over bcrypt's 72
])
def test_user_creation_validates_input(env, bad):
    client, _, _ = env
    assert client.post("/users", headers=hdr(client, "coord"), json=bad).status_code == 422


def test_duplicate_username_is_a_conflict(env):
    client, _, _ = env
    r = client.post("/users", headers=hdr(client, "coord"), json={"username": "field", "password": "A-good-password-1", "role": "viewer"})
    assert r.status_code == 409


def test_only_coordinators_manage_users_and_auditors_can_list(env):
    client, _, _ = env
    body = {"username": "x-user", "password": "A-good-password-1", "role": "viewer"}
    for who in ("field", "viewer", "audit"):
        assert client.post("/users", headers=hdr(client, who), json=body).status_code == 403
    assert client.get("/users", headers=hdr(client, "audit")).status_code == 200
    assert client.get("/users", headers=hdr(client, "field")).status_code == 403
    users = client.get("/users", headers=hdr(client, "coord")).json()
    assert len(users) == 5 and all("password_hash" not in u for u in users)


def test_role_change_and_disable_are_audited_and_take_effect(env):
    client, Session, _ = env
    h = hdr(client, "coord")
    with Session() as db:
        fid = db.scalar(select(User.id).where(User.username == "field"))
    assert client.patch(f"/users/{fid}", headers=h, json={"role": "viewer"}).json()["role"] == "viewer"
    assert client.post("/incidents", headers=hdr(client, "field"), json=INCIDENT).status_code == 403
    assert client.patch(f"/users/{fid}", headers=h, json={"is_active": False}).json()["is_active"] is False
    assert client.post("/auth/login", data={"username": "field", "password": PASSWORD}).status_code == 401
    with Session() as db:
        assert [e.event for e in db.scalars(select(AuditLog).where(AuditLog.event == "user_updated"))] == ["user_updated"] * 2


def test_coordinator_cannot_change_their_own_role_or_status(env):
    client, Session, _ = env
    with Session() as db:
        cid = db.scalar(select(User.id).where(User.username == "coord"))
    assert client.patch(f"/users/{cid}", headers=hdr(client, "coord"), json={"is_active": False}).status_code == 403
    assert client.patch("/users/9999", headers=hdr(client, "coord"), json={"role": "viewer"}).status_code == 404
    assert client.patch(f"/users/{cid}", headers=hdr(client, "coord2"), json={}).status_code == 422


def test_password_reset_and_self_service_change(env):
    client, Session, _ = env
    with Session() as db:
        fid = db.scalar(select(User.id).where(User.username == "field"))
        cid = db.scalar(select(User.id).where(User.username == "coord"))
    assert client.post(f"/users/{fid}/password", headers=hdr(client, "coord"), json={"password": "Brand-new-pass-9"}).status_code == 204
    assert client.post("/auth/login", data={"username": "field", "password": PASSWORD}).status_code == 401
    assert client.post("/auth/login", data={"username": "field", "password": "Brand-new-pass-9"}).status_code == 200
    assert client.post(f"/users/{cid}/password", headers=hdr(client, "coord"), json={"password": "Brand-new-pass-9"}).status_code == 403
    h = hdr(client, "viewer")
    assert client.post("/auth/change-password", headers=h, json={"current_password": "wrong", "new_password": "Another-pass-77"}).status_code == 401
    assert client.post("/auth/change-password", headers=h, json={"current_password": PASSWORD, "new_password": "Another-pass-77"}).status_code == 204
    assert client.post("/auth/login", data={"username": "viewer", "password": "Another-pass-77"}).status_code == 200


# ---------------- incidents and reports ----------------
def test_field_worker_creates_incident_and_everyone_can_read(env):
    client, _, _ = env
    iid = new_incident(client)
    for who in ("viewer", "audit", "coord"):
        assert client.get(f"/incidents/{iid}", headers=hdr(client, who)).json()["status"] == "open"
    assert client.post("/incidents", headers=hdr(client, "viewer"), json=INCIDENT).status_code == 403
    assert client.get("/incidents/9999", headers=hdr(client, "viewer")).status_code == 404


@pytest.mark.parametrize("bad", [
    {"hazard": "meteor"}, {"latitude": 91.0}, {"longitude": 200.0}, {"longitude": None}, {"title": ""}, {"title": "x" * 201},
])
def test_incident_validation(env, bad):
    client, _, _ = env
    r = client.post("/incidents", headers=hdr(client, "coord"), json={**INCIDENT, **bad})
    assert r.status_code == 422


def test_incident_list_filters_and_paging(env):
    client, _, _ = env
    new_incident(client, hazard="flood")
    new_incident(client, hazard="wildfire")
    h = hdr(client, "viewer")
    assert len(client.get("/incidents", headers=h).json()) == 2
    assert [i["hazard"] for i in client.get("/incidents?hazard=wildfire", headers=h).json()] == ["wildfire"]
    assert client.get("/incidents?status=closed", headers=h).json() == []
    assert client.get("/incidents?limit=0", headers=h).status_code == 422
    assert client.get("/incidents?hazard=meteor", headers=h).status_code == 422


def test_only_coordinator_changes_status_and_closing_sets_closed_at(env):
    client, _, _ = env
    iid = new_incident(client)
    assert client.patch(f"/incidents/{iid}", headers=hdr(client, "field"), json={"status": "closed"}).status_code == 403
    closed = client.patch(f"/incidents/{iid}", headers=hdr(client, "coord"), json={"status": "closed"}).json()
    assert closed["status"] == "closed" and closed["closed_at"] is not None
    reopened = client.patch(f"/incidents/{iid}", headers=hdr(client, "coord"), json={"status": "open"}).json()
    assert reopened["closed_at"] is None


def test_reports_are_added_listed_and_blocked_on_closed_incidents(env):
    client, _, _ = env
    iid = new_incident(client)
    r = client.post(f"/incidents/{iid}/reports", headers=hdr(client, "field"), json={"body": "Road under 1 m of water", "latitude": 24.8, "longitude": 92.7})
    assert r.status_code == 201
    assert client.post(f"/incidents/{iid}/reports", headers=hdr(client, "viewer"), json={"body": "x"}).status_code == 403
    assert client.post(f"/incidents/{iid}/reports", headers=hdr(client, "field"), json={"body": ""}).status_code == 422
    assert client.post(f"/incidents/{iid}/reports", headers=hdr(client, "field"), json={"body": "x", "latitude": 1.0}).status_code == 422
    assert [x["body"] for x in client.get(f"/incidents/{iid}/reports", headers=hdr(client, "viewer")).json()] == ["Road under 1 m of water"]
    client.patch(f"/incidents/{iid}", headers=hdr(client, "coord"), json={"status": "closed"})
    assert client.post(f"/incidents/{iid}/reports", headers=hdr(client, "field"), json={"body": "late"}).status_code == 409


def test_recommendation_can_reference_an_incident_but_not_a_missing_one(env):
    client, _, _ = env
    iid = new_incident(client)
    rec = {"hazard": "flood", "district": "Cachar", "state": "Assam", "risk_level": "severe", "action": "Open camps"}
    ok = client.post("/recommendations", headers=hdr(client, "coord"), json={**rec, "incident_id": iid})
    assert ok.status_code == 200 and ok.json()["incident_id"] == iid
    assert client.post("/recommendations", headers=hdr(client, "coord"), json={**rec, "incident_id": 9999}).status_code == 404
    assert client.post("/recommendations", headers=hdr(client, "coord"), json={**rec, "district": "x" * 101}).status_code == 422


def test_responses_never_contain_password_hashes(env):
    client, _, _ = env
    h = hdr(client, "coord")
    for path in ("/me", "/users", "/audit", "/recommendations"):
        assert "password" not in client.get(path, headers=h).text


# ---------------- images ----------------
def test_upload_stores_under_a_random_name_and_downloads_identically(env):
    client, Session, uploads = env
    iid = new_incident(client)
    r = upload(client, iid, name="../../etc/passwd.tif")
    assert r.status_code == 201
    img = r.json()
    assert img["kind"] == "tiff" and img["size_bytes"] == len(TIFF) and img["original_filename"] == "passwd.tif"
    stored = [p.name for p in uploads.iterdir()]
    assert len(stored) == 1 and stored[0].endswith(".tif") and "passwd" not in stored[0]
    d = client.get(f"/images/{img['id']}/file", headers=hdr(client, "viewer"))
    assert d.content == TIFF and d.headers["content-type"] == "image/tiff"
    assert "attachment" in d.headers["content-disposition"] and d.headers["x-content-type-options"] == "nosniff"
    assert client.get(f"/incidents/{iid}/images", headers=hdr(client, "viewer")).json()[0]["id"] == img["id"]


def test_type_is_detected_from_bytes_not_from_the_name(env):
    client, _, uploads = env
    iid = new_incident(client)
    assert upload(client, iid, data=PNG, name="looks-like.tif").json()["kind"] == "png"
    assert upload(client, iid, data=b"<html><script>alert(1)</script>", name="x.png").status_code == 415
    assert upload(client, iid, data=b"", name="empty.tif").status_code == 400
    assert len(list(uploads.iterdir())) == 1           # rejected uploads leave nothing behind


def test_duplicate_upload_to_the_same_incident_is_refused(env):
    client, _, uploads = env
    iid = new_incident(client)
    assert upload(client, iid).status_code == 201
    assert upload(client, iid, name="again.tif").status_code == 409
    assert len(list(uploads.iterdir())) == 1
    other = new_incident(client)
    assert upload(client, other).status_code == 201     # same bytes on another incident are fine


def test_oversize_upload_is_rejected_and_cleaned_up(env, monkeypatch):
    client, _, uploads = env
    monkeypatch.setattr(settings, "MAX_UPLOAD_MB", 1)
    iid = new_incident(client)
    assert upload(client, iid, data=b"II*\x00" + b"\x00" * (1024 * 1024 + 1)).status_code == 413
    assert list(uploads.iterdir()) == []


def test_upload_permissions_and_state_rules(env):
    client, Session, _ = env
    iid = new_incident(client)
    assert upload(client, iid, who="viewer").status_code == 403
    assert upload(client, iid, who="audit").status_code == 403
    assert upload(client, 9999).status_code == 404
    client.patch(f"/incidents/{iid}", headers=hdr(client, "coord"), json={"status": "closed"})
    assert upload(client, iid).status_code == 409
    assert client.get("/images/9999", headers=hdr(client, "viewer")).status_code == 404
    assert client.get("/images/9999/file", headers=hdr(client, "viewer")).status_code == 404


def test_missing_file_on_disk_is_a_clean_404_and_uploads_are_audited(env):
    client, Session, uploads = env
    iid = new_incident(client)
    img = upload(client, iid).json()
    for p in uploads.iterdir():
        p.unlink()
    assert client.get(f"/images/{img['id']}/file", headers=hdr(client, "viewer")).status_code == 404
    with Session() as db:
        assert "image_uploaded" in [e.event for e in db.scalars(select(AuditLog))]
        assert db.scalar(select(ImageAsset.sha256)) == img["sha256"]


def test_everything_requires_a_login(env):
    client, _, _ = env
    for method, path in [("get", "/incidents"), ("post", "/incidents"), ("get", "/users"), ("get", "/images/1"), ("get", "/images/1/file")]:
        assert getattr(client, method)(path).status_code == 401
