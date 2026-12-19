"""Calls the new endpoints in-process, against the database in DATABASE_URL, with a token for an existing user.

  python -m scripts.day2_smoke [--user viewer1]

Needs the flood model registered (scripts.register_models --apply). Writes a few rows to risk_assessments (that is
what the endpoint is for). Prints a compact summary and always exits 0, so one failure does not hide the rest.
"""
import argparse
import sys
import time

import pandas as pd
from fastapi.testclient import TestClient
from sqlalchemy import select

from backend.app.database import SessionLocal
from backend.app.main import app
from backend.app.models import User
from backend.app.security import make_token
from backend.app.services import geo, ml_risk


def show_risk(client, district, state, as_of=None):
    body = {"district": district, "state": state, **({"as_of": as_of} if as_of else {})}
    r = client.post("/risk/ml/flood", json=body)
    if r.status_code != 200:
        print(f"  {district}, {state} as_of={as_of}: HTTP {r.status_code} {r.text[:200]}")
        return
    o = r.json()
    print(f"  {o['district']}, {o['state']} | as_of {o['as_of_requested']} -> weather {o['weather_date_used']} "
          f"(age {o['age_days']} d, stale={o['stale']}) | score {o['risk_score']} {o['risk_level']} rank {o['rank']}/{o['of']} "
          f"| rain7 {o['features']['rain7']} mm, past events {int(o['features']['hist'])} | model {o['model']['version']}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", default="viewer1")
    args = ap.parse_args()
    with SessionLocal() as db:
        user = db.scalar(select(User).where(User.username == args.user, User.is_active)) or db.scalar(select(User).where(User.is_active))
        if not user:
            sys.exit("no active user found")
        token = make_token(user)
    client = TestClient(app)
    client.headers["Authorization"] = "Bearer " + token

    print("== flood model endpoint (first call loads weather and the model; later calls are quick)")
    t0 = time.time()
    table = pd.read_csv(ml_risk.DISTRICTS_CSV)
    picks = list(table.sort_values("risk_score", ascending=False).head(3)[["district", "state_name"]].itertuples(index=False))
    chennai = table[table.district.str.lower().str.contains("chennai")].head(1)
    picks += list(chennai[["district", "state_name"]].itertuples(index=False))
    for district, state in picks:
        show_risk(client, district, state)
    d, s = picks[0]
    show_risk(client, d, s, "2025-06-30")
    show_risk(client, d, s, "2024-08-15")
    print(f"  ({time.time() - t0:.0f} s)")

    print("== routing: nearest hospitals from Chennai, with a reported closure on the best route")
    lat, lon = 13.08, 80.27
    t0 = time.time()
    base = geo.nearby(lat, lon, "hospital", k=3, with_path=True, alternatives=1)
    print(f"  routing={base['routing']} diagnostics={base.get('diagnostics')} ({time.time() - t0:.0f} s)")
    for x in base["results"]:
        print(f"  {x['name'][:40]:<40} {x['road_km']:>6} km  {x['eta_min']:>5} min  (straight {x['straight_km']} km)"
              + (f" | alternatives {x['alternatives']}" if x.get("alternatives") else ""))
    if base["results"] and base["results"][0].get("path"):
        path = base["results"][0]["path"]
        mid = path[len(path) // 2]
        r = client.post("/geo/accessibility", json={"lat": lat, "lon": lon, "kind": "hospital", "k": 3, "alternatives": 1,
                        "blocked": [{"lat": mid[0], "lon": mid[1], "radius_km": 0.4, "reason": "test closure"}]})
        if r.status_code == 200:
            o = r.json()
            print(f"  with a 0.4 km closure at {mid[0]:.4f},{mid[1]:.4f}: segments closed {o['blocked']['road_segments_closed']}, "
                  f"newly unreachable {o['newly_unreachable']}")
            for x in o["results_with_blocks"]:
                print(f"  {x['name'][:40]:<40} {x['road_km']:>6} km  {x['eta_min']:>5} min")
        else:
            print("  accessibility endpoint:", r.status_code, r.text[:200])
    return 0


if __name__ == "__main__":
    sys.exit(main())
