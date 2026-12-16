"""Run the vision API on REAL data: one Sen1Floods11 chip and the saved model, in a throwaway in-memory database.

  python -m scripts.vision_api_check --chip <..._S1Hand.tif> [--label <..._LabelHand.tif>] [--model <model.json>]

Logs in, creates an incident, uploads the chip, analyzes it through the real endpoints and prints the result.
With --label it also compares the predicted water area with the hand-labelled area.
Nothing is written to your real database or upload folder.
"""
import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from backend.app import vision_service
from backend.app.config import settings
from backend.app.database import Base, get_db
from backend.app.main import app
from backend.app.models import User
from backend.app.security import pwd
from ml.vision.sen1floods11 import pixel_area_m2, read_pair

PASSWORD = "Check-pass-123"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chip", required=True, type=Path)
    ap.add_argument("--label", type=Path)
    ap.add_argument("--model", type=Path)
    args = ap.parse_args()

    settings.UPLOAD_DIR = tempfile.mkdtemp(prefix="rescuemesh-vision-check-")
    if args.model:
        settings.VISION_MODEL_PATH = str(args.model)
    vision_service._bundles.clear()

    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    Base.metadata.create_all(engine)
    Session = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)
    with Session() as db:
        db.add(User(username="checker", password_hash=pwd.hash(PASSWORD), role="coordinator"))
        db.commit()

    def _db():
        db = Session()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = _db
    client = TestClient(app)
    token = client.post("/auth/login", data={"username": "checker", "password": PASSWORD}).json()["access_token"]
    h = {"Authorization": "Bearer " + token}
    iid = client.post("/incidents", headers=h, json={"title": "vision check", "hazard": "flood"}).json()["id"]
    up = client.post(f"/incidents/{iid}/images", headers=h, files={"file": (args.chip.name, args.chip.read_bytes())})
    if up.status_code != 201:
        print("upload failed:", up.status_code, up.text)
        return 1
    res = client.post(f"/images/{up.json()['id']}/analyze", headers=h)
    if res.status_code != 201:
        print("analysis failed:", res.status_code, res.json().get("detail"))
        return 1
    body = res.json()
    r = body["result"]
    print(f"model: {body['model_name']}  sha256: {body['model_sha256'][:12]}  threshold: {body['decision_threshold']}  margin: {body['uncertain_margin']}")
    print(f"chip pixels {r['chip_pixels']}  usable {r['usable_fraction']:.1%}  pixel area {r['pixel_area_m2']} m2")
    print(f"water area: {r['water_area_km2']} km2   range: {r['water_area_km2_low']} - {r['water_area_km2_high']} km2")
    print("warnings:", r["warnings"] or "none")
    if args.label:
        image, label, geo = read_pair(args.chip, args.label)
        px = pixel_area_m2(*geo["pixel_deg"], geo["centre_lat"]) / 1e6
        truth = float(((label == 1) & np.isfinite(image).all(axis=0)).sum() * px)
        inside = r["water_area_km2_low"] <= truth <= r["water_area_km2_high"]
        print(f"hand-labelled water: {truth:.4f} km2 -> predicted {r['water_area_km2']} km2; inside the range: {inside}")
        print("(pixels labelled no-data count as not-water here, so this can differ slightly from the evaluation table)")
    print(json.dumps({"status": "OK"}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
