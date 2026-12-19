"""Register the trained and rule-based models in the model registry (table model_versions).

  python -m scripts.register_models            # dry run: shows what would be registered, loads nothing
  python -m scripts.register_models --apply    # writes to the database named by DATABASE_URL

The model files are joblib pickles. Register only files you trained yourself: the API refuses to load any model
file whose hash is not in this registry.
"""
import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HAZ = "data/historical"
GEOJSON = "data/geospatial/administrative/districts/district_nwic.GeoJSON"
WEATHER_PR = f"{HAZ}/weather/nasa_PRECTOTCORR_20201201_20250630.csv"
WEATHER_TX = f"{HAZ}/weather/nasa_T2M_MAX_20201201_20250630.csv"

MODELS = {   # hazard -> (kind, script, artifact, training inputs, notes)
    "flood": ("ml", "ml/risk_flood.py", "models/flood_xgb.joblib",
              [WEATHER_PR, f"{HAZ}/flood/events/India_Flood_Inventory_v3.csv", GEOJSON],
              "Relative ranking of districts (class-weighted XGBoost); trained 2021-2022, tested 2023. Flood events are matched to "
              "districts by name; the inventory has no coordinates."),
    "wildfire": ("ml", "ml/risk_wildfire.py", "models/wildfire_xgb.joblib",
                 [WEATHER_TX, WEATHER_PR, f"{HAZ}/wildfire/events/wildfire_detections_clean.csv", GEOJSON],
                 "UNDER REVIEW: barely better than predicting 'same as yesterday' (persistence). Do not use for prioritisation."),
    "drought": ("ml", "ml/risk_drought.py", "models/drought_xgb.joblib",
                [f"{HAZ}/drought/events/india_historical_drought_indicator.csv"],
                "Subdivision-level risk; no approved mapping to districts, so the API does not serve it."),
    "earthquake": ("rule_based", "ml/hazard_earthquake.py", None, [f"{HAZ}/earthquake/events/usgs_earthquakes_india_region_2000_2024.csv"],
                   "Frequency and maximum magnitude of USGS M4+ events within 100 km of the district centre."),
    "cyclone": ("rule_based", "ml/hazard_cyclone.py", None, [f"{HAZ}/cyclone/events/ibtracs_india_tracks.csv"],
                "IBTrACS historical storm frequency and intensity."),
    "landslide": ("rule_based", "ml/hazard_landslide.py", None, [f"{HAZ}/landslide/events/nasa_india_landslide_catalog.csv"],
                  "NASA landslide catalog; the catalog ends in 2016."),
    "tsunami": ("rule_based", "ml/hazard_tsunami.py", None, [f"{HAZ}/tsunami/events/noaa_tsunami_india_events.csv", GEOJSON],
                "NOAA historical tsunami exposure and distance to coast; very few events, so low confidence."),
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def describe(root: Path, rel: str) -> str:
    p = root / rel
    if not p.is_file():
        return f"{rel} (MISSING)"
    return f"{Path(rel).name} (sha256 {sha256(p)[:12]}, {p.stat().st_size / 1e6:.1f} MB)"


def plan(root: Path) -> list[dict]:
    rows = []
    for hazard, (kind, script, artifact, inputs, notes) in MODELS.items():
        script_p = root / script
        art_p = root / artifact if artifact else None
        target = art_p if kind == "ml" else script_p
        if not target.is_file():
            rows.append({"hazard": hazard, "kind": kind, "status": "skipped: file not found", "file": str(target)})
            continue
        metrics_p = root / "data" / "processed" / "hazards" / f"{hazard}_metrics.json"
        provenance = (f"Built by {script} ({describe(root, script)}) from: " + "; ".join(describe(root, i) for i in inputs))
        rows.append({
            "hazard": hazard, "kind": kind, "status": "ready", "version": sha256(target)[:12],
            "artifact_path": artifact, "file": str(target), "notes": notes, "data_provenance": provenance,
            "trained_at": datetime.fromtimestamp(target.stat().st_mtime, tz=timezone.utc),
            "metrics": json.loads(metrics_p.read_text()) if metrics_p.is_file() else None,
        })
    return rows


def apply(db, root: Path, rows: list[dict]) -> list[str]:
    from backend.app.services import model_registry
    from ml.inference.artifacts import load_artifact

    report = []
    for r in rows:
        if r["status"] != "ready":
            report.append(f"{r['hazard']:<11} {r['status']} {r['file']}")
            continue
        features = None
        if r["kind"] == "ml":
            art = load_artifact(r["file"], r["hazard"], expected_sha256=r["version"], allowed_root=root / "models")
            features = list(art.features)
        row, created = model_registry.register(
            db, hazard=r["hazard"], version=r["version"], kind=r["kind"], artifact_path=r["artifact_path"],
            trained_at=r["trained_at"], metrics=r["metrics"], features=features,
            data_provenance=r["data_provenance"], notes=r["notes"])
        report.append(f"{r['hazard']:<11} {r['kind']:<10} version {r['version']} {'REGISTERED' if created else 'already registered'}")
    db.commit()
    return report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--root", type=Path, default=ROOT)
    args = ap.parse_args(argv)
    rows = plan(args.root)
    if not args.apply:
        for r in rows:
            print(f"{r['hazard']:<11} {r['kind']:<10} {r.get('version', '-'):<13} {r['status']}")
        print("Dry run only. Add --apply to register (model files are loaded to read their feature lists).")
        return 0
    from backend.app.database import SessionLocal
    with SessionLocal() as db:
        for line in apply(db, args.root, rows):
            print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
