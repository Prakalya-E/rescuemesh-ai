"""End-to-end check of the whole workflow on the database named by DATABASE_URL.

  python -m scripts.e2e_postgres_smoke

Real logins, real HTTP calls (in-process), real PostgreSQL. It creates users and incidents, so run it ONLY
against a throwaway, freshly migrated database. It refuses to run on SQLite or on a database that has users.
"""
import secrets
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

from fastapi.testclient import TestClient
from sqlalchemy import text

from backend.app.config import settings
from backend.app.database import SessionLocal, engine
from backend.app.main import app
from scripts.seed_users import upsert_user

TIFF = b"II*\x00" + b"\x08\x00\x00\x00" + b"\x00" * 64
REC = {"hazard": "flood", "district": "Cachar", "state": "Assam", "risk_level": "severe", "action": "Open relief camps"}
PASSWORDS = {}


def check(name, condition, detail=""):
    if not condition:
        print(f"FAIL - {name} {detail}")
        raise SystemExit(1)
    print(f"ok - {name}")


def login(client, user, password=None):
    return client.post("/auth/login", data={"username": user, "password": password or PASSWORDS[user]})


def hdr(client, user):
    r = login(client, user)
    assert r.status_code == 200, (user, r.status_code, r.text)
    return {"Authorization": "Bearer " + r.json()["access_token"]}


def main() -> int:
    if engine.dialect.name != "postgresql":
        sys.exit("Refusing to run: DATABASE_URL must point at PostgreSQL")
    with SessionLocal() as db:
        if db.execute(text("select count(*) from users")).scalar():
            sys.exit("Refusing to run: this database already has users. Use a fresh throwaway database.")
        for name, role in [("coord1", "coordinator"), ("coord2", "coordinator"), ("coord3", "coordinator"),
                           ("field1", "field_worker"), ("viewer1", "viewer"), ("auditor1", "auditor")]:
            PASSWORDS[name] = secrets.token_urlsafe(16)
            upsert_user(db, name, role, PASSWORDS[name])
    settings.UPLOAD_DIR = tempfile.mkdtemp(prefix="rescuemesh-e2e-")
    c = TestClient(app)

    # login and roles
    check("every role can log in", all(login(c, u).status_code == 200 for u in PASSWORDS))
    check("wrong password is refused", login(c, "coord1", "not-the-password").status_code == 401)
    check("/me returns the right role", c.get("/me", headers=hdr(c, "field1")).json()["role"] == "field_worker")

    # incident, report, image
    r = c.post("/incidents", headers=hdr(c, "field1"), json={"title": "River breach", "hazard": "flood", "district": "Cachar",
                                                              "state": "Assam", "latitude": 24.83, "longitude": 92.78})
    check("field worker creates an incident", r.status_code == 201, r.text)
    iid = r.json()["id"]
    check("viewer cannot create an incident", c.post("/incidents", headers=hdr(c, "viewer1"), json={"title": "x", "hazard": "flood"}).status_code == 403)
    check("field worker files a report", c.post(f"/incidents/{iid}/reports", headers=hdr(c, "field1"), json={"body": "Road flooded"}).status_code == 201)
    up = c.post(f"/incidents/{iid}/images", headers=hdr(c, "field1"), files={"file": ("chip.tif", TIFF)})
    check("TIFF upload accepted", up.status_code == 201, up.text)
    check("duplicate upload refused", c.post(f"/incidents/{iid}/images", headers=hdr(c, "field1"), files={"file": ("again.tif", TIFF)}).status_code == 409)
    check("HTML disguised as an image refused", c.post(f"/incidents/{iid}/images", headers=hdr(c, "field1"), files={"file": ("x.png", b"<html></html>")}).status_code == 415)
    check("download returns the same bytes", c.get(f"/images/{up.json()['id']}/file", headers=hdr(c, "viewer1")).content == TIFF)

    # vision: real tiny model, real TIFF, real API, stored as JSONB (skipped where the vision libraries are absent)
    try:
        import numpy as np
        import tifffile
        import xgboost  # noqa: F401
        have_vision = True
    except ImportError:
        have_vision = False
        print("skip - vision step (tifffile / xgboost not installed here)")
    if have_vision:
        from backend.app import vision_service
        from ml.vision import pixel_classifier as pc
        from ml.vision.sen1floods11 import masked_target

        rng = np.random.default_rng(0)
        label = np.zeros((64, 64), dtype=np.int16)
        label[:, :21] = 1
        chips = []
        for _ in range(3):
            vh = np.where(label == 1, -25.0, -12.0) + rng.normal(0, 2.0, label.shape)
            chips.append((np.stack([vh + 6.0, vh]).astype(np.float32), label))
        X, y = pc.sample_rows([pc.pixel_features(i) for i, _ in chips], [masked_target(i, l).ravel() for i, l in chips], per_chip=3000)
        model = pc.make_model(3, 30)
        model.fit(X, y)
        model_dir = tempfile.mkdtemp(prefix="rescuemesh-e2e-model-")
        pc.save_model(model, model_dir + "/m.json", {"name": "e2e-model", "hyperparameters": {"threshold": 0.4}})
        settings.VISION_MODEL_PATH = model_dir + "/m.json"
        vision_service._bundles.clear()
        chip_path = model_dir + "/chip.tif"
        tifffile.imwrite(chip_path, chips[0][0], extratags=[(33550, "d", 3, (8.98e-05, 8.98e-05, 0.0), True),
                                                            (33922, "d", 6, (0, 0, 0, 93.0, 26.6, 0), True)])
        with open(chip_path, "rb") as fh:
            chip_bytes = fh.read()
        img = c.post(f"/incidents/{iid}/images", headers=hdr(c, "field1"), files={"file": ("chip.tif", chip_bytes)})
        check("radar chip uploaded", img.status_code == 201, img.text)
        res = c.post(f"/images/{img.json()['id']}/analyze", headers=hdr(c, "field1"))
        check("vision analysis succeeds on Postgres", res.status_code == 201, res.text)
        body = res.json()
        check("analysis records the model that produced it", body["model_name"] == "e2e-model" and len(body["model_sha256"]) == 64)
        check("water fraction is plausible for the synthetic chip", abs(body["result"]["water_fraction_of_usable"] - 21 / 64) < 0.1)
        check("viewer can read the analysis", c.get(f"/analyses/{body['id']}", headers=hdr(c, "viewer1")).json()["result"] == body["result"])
        check("viewer cannot run an analysis", c.post(f"/images/{img.json()['id']}/analyze", headers=hdr(c, "viewer1")).status_code == 403)

    # human approval gate
    rec = c.post("/recommendations", headers=hdr(c, "coord1"), json={**REC, "incident_id": iid})
    check("coordinator creates a recommendation linked to the incident", rec.status_code == 200 and rec.json()["incident_id"] == iid, rec.text)
    rid = rec.json()["id"]
    check("field worker cannot decide", c.post(f"/recommendations/{rid}/decision", headers=hdr(c, "field1"), json={"approve": True}).status_code == 403)
    check("creator cannot approve their own recommendation", c.post(f"/recommendations/{rid}/decision", headers=hdr(c, "coord1"), json={"approve": True}).status_code == 403)

    # two coordinators decide at the same moment: exactly one must win
    tokens = [hdr(c, "coord2"), hdr(c, "coord3")]

    def decide(h):
        return TestClient(app).post(f"/recommendations/{rid}/decision", headers=h, json={"approve": True, "reason": "Verified with field team"}).status_code

    with ThreadPoolExecutor(2) as pool:
        codes = sorted(pool.map(decide, tokens))
    check("simultaneous decisions: exactly one wins, one is told it is already decided", codes == [200, 409], str(codes))
    final = [x for x in c.get("/recommendations", headers=hdr(c, "viewer1")).json() if x["id"] == rid][0]
    check("decision recorded with who, when and why", final["status"] == "approved" and final["decided_at"] and final["decision_reason"] and final["decided_by"] != final["created_by"])

    # audit
    events = [e["event"] for e in c.get("/audit", headers=hdr(c, "auditor1")).json()]
    for needed in ("incident_created", "report_added", "image_uploaded", "recommendation_created",
                   "recommendation_self_decision_blocked", "recommendation_approved", "login_failed"):
        check(f"audit log contains {needed}", needed in events)
    check("field worker cannot read the audit log", c.get("/audit", headers=hdr(c, "field1")).status_code == 403)
    with SessionLocal() as db:
        try:
            db.execute(text("update audit_log set detail = 'tampered'"))
            db.commit()
            tampered = True
        except Exception:
            db.rollback()
            tampered = False
    check("database refuses to edit the audit log", not tampered)

    # user management and lockout
    check("coordinator disables a user", c.patch(f"/users/{[u for u in c.get('/users', headers=hdr(c, 'coord1')).json() if u['username'] == 'viewer1'][0]['id']}",
                                                headers=hdr(c, "coord1"), json={"is_active": False}).status_code == 200)
    check("disabled user cannot log in", login(c, "viewer1").status_code == 401)
    for _ in range(settings.LOGIN_MAX_FAILURES):
        login(c, "field1", "wrong-password-xx")
    check("repeated failures lock the account", login(c, "field1").status_code == 429)
    check("other accounts are unaffected", login(c, "coord2").status_code == 200)
    print("E2E OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
