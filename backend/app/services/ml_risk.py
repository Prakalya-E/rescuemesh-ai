"""Flood risk from the registered, trained model, computed from weather data (not read from a stored table).

Scores are RELATIVE rankings across districts for one weather day. They are not probabilities and not warnings.
The weather files end on a fixed date; for any later date the result is flagged stale and says which day it used.
"""
import threading
from datetime import date
from pathlib import Path

import pandas as pd

from ml.inference import flood
from ml.inference.artifacts import file_sha256, load_artifact

ROOT = Path(__file__).resolve().parents[3]
MODEL_PATH = ROOT / "models" / "flood_xgb.joblib"
DISTRICTS_CSV = ROOT / "data" / "processed" / "hazards" / "flood_district.csv"
INVENTORY_CSV = ROOT / "data" / "historical" / "flood" / "events" / "India_Flood_Inventory_v3.csv"
WEATHER_CSV = ROOT / "data" / "historical" / "weather" / "nasa_PRECTOTCORR_20201201_20250630.csv"
WEATHER_CACHE = ROOT / "data" / "processed" / "weather_cache" / "flood_rain.npz"
STALE_AFTER_DAYS = 7

LIMITATIONS = (
    "A relative ranking of districts for one weather day. Not a probability, a forecast or an official warning.",
    "The model was trained on 2021-2022 and tested on 2023, with flood events matched to districts by name; events "
    "that could not be matched were left out.",
    "Rainfall comes from a coarse satellite-based grid at the cell nearest the district centre, not a local gauge.",
)


class MlRiskUnavailable(RuntimeError):
    """A required model or data file is missing."""


class ModelNotRegistered(MlRiskUnavailable):
    """The model file's hash is not in the registry, so it was not loaded."""


class UnknownDistrict(KeyError):
    pass


class AmbiguousDistrict(ValueError):
    pass


class FloodEngine:
    def __init__(self, artifact, districts, feat, hist, days):
        self.artifact, self.districts, self.feat, self.hist, self.days = artifact, districts, feat, hist, days
        self._scores: dict = {}

    @classmethod
    def load(cls, registered_versions: set[str] | None) -> "FloodEngine":
        """registered_versions=None skips the registry check (verification scripts only)."""
        for p in (MODEL_PATH, DISTRICTS_CSV, INVENTORY_CSV):
            if not Path(p).is_file():
                raise MlRiskUnavailable(f"Required file not found: {p}")
        sha = file_sha256(MODEL_PATH)
        if registered_versions is not None and sha[:12] not in registered_versions:
            raise ModelNotRegistered(
                f"Model file {MODEL_PATH.name} (hash {sha[:12]}) is not registered. Run scripts/register_models.py after "
                "checking the file is one you trained.")
        artifact = load_artifact(MODEL_PATH, "flood", expected_sha256=sha, allowed_root=MODEL_PATH.parent)

        if Path(WEATHER_CACHE).is_file():
            lats, lons, days, grid = flood.load_grid(WEATHER_CACHE)
        else:
            if not Path(WEATHER_CSV).is_file():
                raise MlRiskUnavailable(f"Weather file not found: {WEATHER_CSV}")
            lats, lons, days, grid = flood.build_rain_grid(pd.read_csv(WEATHER_CSV))
            Path(WEATHER_CACHE).parent.mkdir(parents=True, exist_ok=True)
            flood.save_grid(WEATHER_CACHE, lats, lons, days, grid)

        districts = pd.read_csv(DISTRICTS_CSV)[["district", "state", "state_name", "lat", "lon"]].reset_index(drop=True)
        R = flood.district_series(grid, lats, lons, districts.lat.values, districts.lon.values)
        hist = flood.history_counts(districts, pd.read_csv(INVENTORY_CSV, low_memory=False))
        return cls(artifact, districts, flood.rolling_features(R), hist, days)

    @property
    def version(self) -> str:
        return self.artifact.version

    def _table(self, as_of):
        t = flood.resolve_day_index(self.days, as_of)
        if t not in self._scores:
            self._scores[t] = flood.score_all(self.artifact, self.districts, self.feat, self.hist, self.days, as_of=self.days[t])
        return self._scores[t]

    def find(self, district: str, state: str | None):
        d = self.districts
        hit = d[d.district.str.lower() == district.strip().lower()]
        if state:
            s = state.strip().lower()
            narrowed = hit[(hit.state_name.str.lower() == s) | (hit.state.astype(str).str.lower() == s)]
            hit = narrowed
        if hit.empty:
            raise UnknownDistrict(f"District not found: {district}" + (f" in {state}" if state else ""))
        if len(hit) > 1:
            raise AmbiguousDistrict("More than one district has this name; add the state. Candidates: "
                                    + ", ".join(sorted(set(hit.state_name.astype(str)))))
        return int(hit.index[0])

    def assess(self, district: str, state: str | None = None, as_of: date | None = None) -> dict:
        i = self.find(district, state)
        table, X, t = self._table(as_of)
        row = table.iloc[i]
        feats = {k: round(float(X.iloc[i][k]), 3) for k in self.artifact.features}
        requested = pd.Timestamp(as_of) if as_of else pd.Timestamp(date.today())
        weather_day = self.days[t]
        age = int((requested.normalize() - weather_day.normalize()).days)
        stale = age > STALE_AFTER_DAYS
        return {
            "hazard": "flood",
            "district": str(row.district), "state": str(row.state_name),
            "latitude": float(row.lat), "longitude": float(row.lon),
            "risk_score": float(row.risk_score), "risk_level": str(row.risk_level),
            "score_type": "relative_ranking_not_probability",
            "rank": int((table.risk_score > row.risk_score).sum()) + 1, "of": int(len(table)),
            "as_of_requested": str(requested.date()), "weather_date_used": str(weather_day.date()),
            "age_days": age, "stale": stale,
            "features": feats,
            "model": {"hazard": "flood", "version": self.version, "type": "XGBoost classifier",
                      "trained": "2021-2022, tested on 2023"},
            "evidence": [
                f"Rain in the last 7 days at the nearest weather grid cell: {feats['rain7']} mm; last 30 days: {feats['rain30']} mm.",
                f"Flood events recorded in this district before 2021 (matched by name): {int(feats['hist'])}.",
                f"Ranked {int((table.risk_score > row.risk_score).sum()) + 1} of {len(table)} districts on {weather_day.date()}.",
            ] + ([f"The weather data used ends on {weather_day.date()}, {age} days before the requested date, so this "
                  "describes that day and not current conditions."] if stale else []),
            "limitations": list(LIMITATIONS),
        }


_engine = None
_lock = threading.Lock()


def get_flood_engine(registered_versions: set[str]) -> FloodEngine:
    global _engine
    with _lock:
        if _engine is None or _engine.version not in registered_versions:
            _engine = FloodEngine.load(registered_versions)
        return _engine


def reset_engine() -> None:
    global _engine
    with _lock:
        _engine = None
