"""Read-only data and routing diagnostics. Changes nothing in the project.

  python -m scripts.day2_diagnostics --out <new file>.json [--skip-routing]

Reports on: model files, hazard tables, weather files, facility files, the tsunami events, road zones and their
overlap, how connected the road network is (old end-points-only method vs the junction-aware method), and routing
results for three sample places. Each section is independent: a failure in one is recorded and the rest still run.
"""
import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SAMPLE_PLACES = {"Guwahati (Assam)": (26.14, 91.74), "Chennai (Tamil Nadu)": (13.08, 80.27), "Delhi": (28.61, 77.21)}


def section(report, name, fn):
    t0 = time.time()
    try:
        report[name] = fn()
    except Exception as exc:                      # one broken section must not hide the others
        report[name] = {"error": f"{type(exc).__name__}: {exc}"}
    print(f"[{time.time() - t0:5.1f}s] {name}")


def artifacts(root):
    from ml.inference.artifacts import file_sha256
    out = {}
    files = sorted((root / "models").glob("*.joblib"))
    if not files:
        raise FileNotFoundError(f"no .joblib model files in {root / 'models'}")
    for p in files:
        info = {"size_kb": round(p.stat().st_size / 1024), "sha256_12": file_sha256(p)[:12]}
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                import joblib
                obj = joblib.load(p)
                model = obj["model"]
                info.update(loads=True, features=list(obj["features"]), n_estimators=getattr(model, "n_estimators", None),
                            n_features_in=getattr(model, "n_features_in_", None))
            except Exception as exc:
                info.update(loads=False, error=f"{type(exc).__name__}: {exc}")
        info["load_warnings"] = sorted({str(w.message)[:160] for w in caught})[:3]
        out[p.name] = info
    return out


def hazard_tables(root):
    out = {}
    files = sorted((root / "data/processed/hazards").glob("*_district.csv"))
    if not files:
        raise FileNotFoundError(f"no *_district.csv files in {root / 'data/processed/hazards'}")
    for p in files:
        df = pd.read_csv(p)
        out[p.name] = {"rows": len(df), "as_of": sorted(df.as_of.astype(str).unique())[:3] if "as_of" in df else None,
                       "levels": df.risk_level.value_counts().to_dict() if "risk_level" in df else None,
                       "score_range": [float(df.risk_score.min()), float(df.risk_score.max())] if "risk_score" in df else None}
    return out


def weather(root):
    out = {}
    files = sorted((root / "data/historical/weather").glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"no weather CSV files in {root / 'data/historical/weather'}")
    for p in files:
        w = pd.read_csv(p, usecols=["LAT", "LON", "YEAR", "DOY"])
        d = pd.to_datetime(w.YEAR.astype(str) + "-01-01") + pd.to_timedelta(w.DOY - 1, unit="D")
        out[p.name] = {"rows": len(w), "first_day": str(d.min().date()), "last_day": str(d.max().date()),
                       "grid_cells": int(w[["LAT", "LON"]].drop_duplicates().shape[0]),
                       "days_old_today": int((pd.Timestamp.today().normalize() - d.max()).days)}
    return out


def facilities(root):
    from backend.app.services import geo
    out = {}
    for kind, p in geo.FAC_FILES.items():
        raw = pd.read_csv(p, low_memory=False)
        clean = geo.load_facilities(kind)
        entry = {"raw_rows": len(raw), "usable_rows": len(clean), "dropped": len(raw) - len(clean),
                 "unnamed": int(clean.name.str.startswith("Unnamed").sum()),
                 "duplicate_points": int(clean.duplicated(["lat", "lon"]).sum()),
                 "lat_range": [round(float(clean.lat.min()), 2), round(float(clean.lat.max()), 2)],
                 "lon_range": [round(float(clean.lon.min()), 2), round(float(clean.lon.max()), 2)]}
        if "state" in clean:
            entry["top_states"] = clean.state.value_counts().head(8).to_dict()
        out[kind] = entry
    return out


def tsunami(root):
    df = pd.read_csv(root / "data/historical/tsunami/events/noaa_tsunami_india_events.csv")
    return {"rows": len(df), "columns": list(df.columns)[:14],
            "events": df.iloc[:, :9].astype(str).values.tolist()}


def roads(root):
    from pyogrio import read_info
    zones = []
    for shp in sorted((root / "data/geospatial/roads").rglob("gis_osm_roads_free_1.shp")):
        info = read_info(str(shp))
        zones.append({"zone": str(shp.relative_to(root / "data/geospatial/roads").parent), "features": int(info["features"]),
                      "bounds": [round(float(x), 2) for x in info["total_bounds"]]})
    overlaps = []
    for i, a in enumerate(zones):
        for b in zones[i + 1:]:
            w = min(a["bounds"][2], b["bounds"][2]) - max(a["bounds"][0], b["bounds"][0])
            h = min(a["bounds"][3], b["bounds"][3]) - max(a["bounds"][1], b["bounds"][1])
            if w > 0 and h > 0:
                area_a = (a["bounds"][2] - a["bounds"][0]) * (a["bounds"][3] - a["bounds"][1])
                area_b = (b["bounds"][2] - b["bounds"][0]) * (b["bounds"][3] - b["bounds"][1])
                overlaps.append({"a": a["zone"], "b": b["zone"], "share_of_smaller_zone": round(w * h / min(area_a, area_b), 3)})
    return {"zones": zones, "bounding_box_overlaps": overlaps}


def network(root):
    from backend.app.services import geo
    out = {}
    for name, (lat, lon) in SAMPLE_PLACES.items():
        zones = geo._candidate_zones(lat, lon)
        if not zones:
            out[name] = "no road zone covers this point"
            continue
        t0 = time.time()
        out[name] = {"zone": Path(zones[0]).parent.name,
                     "stats": geo.network_stats(zones[0], round(lat * 2) / 2, round(lon * 2) / 2),
                     "seconds": round(time.time() - t0, 1)}
    return out


def routing(root):
    from backend.app.services import geo
    out = {}
    for name, (lat, lon) in SAMPLE_PLACES.items():
        t0 = time.time()
        r = geo.nearby(lat, lon, "hospital", k=3)
        out[name] = {"routing": r["routing"], "note": r["note"], "diagnostics": r.get("diagnostics"),
                     "nearest": [{k: x[k] for k in ("name", "road_km", "eta_min", "straight_km")} for x in r["results"]],
                     "seconds": round(time.time() - t0, 1)}
    return out


def sqlite_db(root):
    import sqlite3
    p = root / "rescuemesh.db"
    if not p.is_file():
        return "no rescuemesh.db"
    c = sqlite3.connect(f"file:{p.as_posix()}?mode=ro", uri=True)
    return {n: c.execute(f'select count(*) from "{n}"').fetchone()[0]
            for (n,) in c.execute("select name from sqlite_master where type='table' order by 1")}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--skip-routing", action="store_true")
    args = ap.parse_args(argv)
    if args.out.exists():
        sys.exit(f"Refusing to overwrite {args.out}")
    report = {}
    for name, fn in [("model_files", artifacts), ("hazard_tables", hazard_tables), ("weather_files", weather),
                     ("facilities", facilities), ("tsunami_events", tsunami), ("road_zones", roads),
                     ("old_sqlite_database", sqlite_db)] + ([] if args.skip_routing else
                    [("road_network_connectivity", network), ("routing_samples", routing)]):
        section(report, name, lambda fn=fn: fn(args.root))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")
    print(f"\nfull report: {args.out}\n")
    print(json.dumps({k: v for k, v in report.items() if k != "tsunami_events"}, indent=1, default=str)[:9000])
    t = report.get("tsunami_events")
    if isinstance(t, dict) and "events" in t:
        print("\ntsunami events (first 9 columns):")
        for row in t["events"]:
            print("  ", " | ".join(x[:22] for x in row))
    return 0


if __name__ == "__main__":
    sys.exit(main())
