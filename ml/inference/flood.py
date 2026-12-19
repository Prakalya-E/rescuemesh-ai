"""Flood risk features and scoring, mirroring ml/risk_flood.py exactly.

Training used: daily rainfall (NASA POWER PRECTOTCORR) at the grid cell nearest each district centre; rolling
rainfall sums over 1, 3, 7, 14 and 30 days; the count of flood events recorded in that district before 2021;
the district centre; and the day of year as sine and cosine. Scores are relative rankings across districts.
"""
import re

import numpy as np
import pandas as pd

from .levels import to_level

HISTORY_BEFORE = "2021-01-01"
WINDOWS = (3, 7, 14, 30)


def nrm(s) -> str:
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


def build_rain_grid(frame: pd.DataFrame):
    """frame: columns LAT, LON, YEAR, DOY, PRECTOTCORR -> (lats, lons, days, grid[lat, lon, day])."""
    date = pd.to_datetime(frame.YEAR.astype(str) + "-01-01") + pd.to_timedelta(frame.DOY - 1, unit="D")
    lats = np.sort(frame.LAT.unique())
    lons = np.sort(frame.LON.unique())
    days = pd.DatetimeIndex(np.sort(date.unique()))
    v = frame.PRECTOTCORR.values.astype(np.float32)
    v[v < 0] = 0
    grid = np.zeros((len(lats), len(lons), len(days)), np.float32)
    grid[np.searchsorted(lats, frame.LAT.values), np.searchsorted(lons, frame.LON.values), days.get_indexer(date)] = v
    return lats, lons, days, grid


def save_grid(path, lats, lons, days, grid) -> None:
    np.savez_compressed(path, lats=lats, lons=lons, days=days.values.astype("datetime64[ns]").astype(np.int64), grid=grid)


def load_grid(path):
    z = np.load(path)
    return z["lats"], z["lons"], pd.DatetimeIndex(z["days"].astype("datetime64[ns]")), z["grid"]


def district_series(grid, lats, lons, d_lat, d_lon) -> np.ndarray:
    """Daily rainfall at the grid cell nearest each district centre: array [district, day]."""
    dl = np.abs(lats[None, :] - np.asarray(d_lat)[:, None]).argmin(1)
    do = np.abs(lons[None, :] - np.asarray(d_lon)[:, None]).argmin(1)
    return grid[dl, do, :]


def rolling_features(R: np.ndarray) -> dict:
    cs = np.cumsum(R, axis=1)

    def roll(n):
        out = cs.copy()
        out[:, n:] = cs[:, n:] - cs[:, :-n]
        return out

    return {"rain1": R, "rain3": roll(3), "rain7": roll(7), "rain14": roll(14), "rain30": roll(30)}


def history_counts(districts: pd.DataFrame, inventory: pd.DataFrame) -> np.ndarray:
    """Flood events recorded before 2021 per district (events are matched to districts by name)."""
    nd = len(districts)
    by_ds, by_d = {}, {}
    for i, (dn, sn) in enumerate(zip(districts.district, districts.state_name)):
        by_ds[(nrm(sn), nrm(dn))] = i
        by_d.setdefault(nrm(dn), []).append(i)

    def match(state, dist):
        k = (nrm(state), nrm(dist))
        if k in by_ds:
            return by_ds[k]
        c = by_d.get(nrm(dist), [])
        return c[0] if len(c) == 1 else None

    inv = inventory.copy()
    inv["date"] = pd.to_datetime(inv["Start Date"], dayfirst=True, errors="coerce").dt.normalize()
    inv = inv.dropna(subset=["date"])
    inv["dname"] = inv["Districts"].fillna(inv["Location"]).astype(str).str.split(r"\s*[,;]\s*|\s+and\s+", regex=True)
    ev = inv[["date", "State", "dname"]].explode("dname")
    ev["dname"] = ev.dname.astype(str).str.strip()
    ev = ev[ev.dname.str.len() > 1].copy()
    ev["di"] = [match(s, n) for s, n in zip(ev.State, ev.dname)]
    ev = ev.dropna(subset=["di"]).copy()
    ev["di"] = ev.di.astype(int)
    return np.bincount(ev[ev.date < HISTORY_BEFORE].di, minlength=nd).astype(float)


def resolve_day_index(days: pd.DatetimeIndex, as_of=None) -> int:
    """Index of the latest weather day on or before as_of (the last day when as_of is None)."""
    if as_of is None:
        return len(days) - 1
    t = int(days.searchsorted(pd.Timestamp(as_of), side="right")) - 1
    if t < 0:
        raise ValueError(f"as_of {pd.Timestamp(as_of).date()} is before the first weather day {days[0].date()}")
    return t


def feature_table(feat: dict, hist, districts: pd.DataFrame, days: pd.DatetimeIndex, t: int) -> pd.DataFrame:
    row = pd.DataFrame({k: M[:, t] for k, M in feat.items()})
    row["hist"] = hist
    row["lat"] = districts.lat.values
    row["lon"] = districts.lon.values
    dd = days[t].day_of_year
    row["msin"] = np.sin(2 * np.pi * dd / 365.25)
    row["mcos"] = np.cos(2 * np.pi * dd / 365.25)
    return row


def score_all(artifact, districts: pd.DataFrame, feat: dict, hist, days: pd.DatetimeIndex, as_of=None):
    """Score every district for the weather day at/before as_of. Returns (table, feature table, day index)."""
    t = resolve_day_index(days, as_of)
    X = feature_table(feat, hist, districts, days, t)
    missing = [f for f in artifact.features if f not in X.columns]
    if missing:
        raise ValueError(f"model needs features this pipeline does not build: {missing}")
    p = artifact.model.predict_proba(X[list(artifact.features)])[:, 1].round(4)
    out = districts[["district", "state", "state_name", "lat", "lon"]].copy().reset_index(drop=True)
    out["risk_score"] = p
    out["risk_level"] = to_level(p)
    out["weather_date"] = str(days[t].date())
    return out, X, t
