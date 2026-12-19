"""Flood inference building blocks: features match the training script's logic, artifacts load safely."""
import joblib
import numpy as np
import pandas as pd
import pytest

pytest.importorskip("xgboost")

from ml.inference import artifacts, flood
from ml.inference.levels import to_level
from ml_fixtures import FEATURES, districts_frame, inventory_frame, train_tiny_model, weather_frame


@pytest.fixture(scope="module")
def grid():
    return flood.build_rain_grid(weather_frame())


def test_grid_zero_fills_gaps_and_clips_negative_missing_codes(grid):
    lats, lons, days, g = grid
    assert g.shape == (3, 3, 60) and (g >= 0).all() and days[0] == pd.Timestamp("2021-03-01") and days[-1] == pd.Timestamp("2021-04-29")


def test_nearest_cell_selection(grid):
    lats, lons, days, g = grid
    R = flood.district_series(g, lats, lons, [10.05, 10.9], [70.1, 70.95])
    assert np.array_equal(R[0], g[0, 0]) and np.array_equal(R[1], g[2, 2])


def test_rolling_sums_equal_plain_window_sums(grid):
    lats, lons, days, g = grid
    R = flood.district_series(g, lats, lons, districts_frame().lat, districts_frame().lon)
    feat = flood.rolling_features(R)
    for n, key in [(3, "rain3"), (7, "rain7"), (14, "rain14"), (30, "rain30")]:
        for t in (0, 2, n - 1, n, 40, 59):
            assert np.allclose(feat[key][:, t], R[:, max(0, t - n + 1):t + 1].sum(axis=1), atol=1e-3)
    assert np.array_equal(feat["rain1"], R)


def test_features_match_the_training_script_lines_exactly(grid):
    """Oracle: the feature code of ml/risk_flood.py, copied statement for statement, on the same inputs."""
    frame, d, inv = weather_frame(), districts_frame(), inventory_frame()
    w = frame.copy()
    w["date"] = pd.to_datetime(w.YEAR.astype(str) + "-01-01") + pd.to_timedelta(w.DOY - 1, unit="D")
    lats = np.sort(w.LAT.unique()); lons = np.sort(w.LON.unique())
    days = pd.DatetimeIndex(np.sort(w.date.unique()))
    g = np.zeros((len(lats), len(lons), len(days)), np.float32)
    v = w.PRECTOTCORR.values.astype(np.float32); v[v < 0] = 0
    g[np.searchsorted(lats, w.LAT.values), np.searchsorted(lons, w.LON.values), days.get_indexer(w.date)] = v
    dl = np.abs(lats[None, :] - d.lat.values[:, None]).argmin(1)
    do = np.abs(lons[None, :] - d.lon.values[:, None]).argmin(1)
    R0 = g[dl, do, :]
    cs = np.cumsum(R0, axis=1)

    def roll(n):
        out = cs.copy(); out[:, n:] = cs[:, n:] - cs[:, :-n]; return out

    want = {"rain1": R0, "rain3": roll(3), "rain7": roll(7), "rain14": roll(14), "rain30": roll(30)}

    la, lo, dy, gr = grid
    R = flood.district_series(gr, la, lo, d.lat.values, d.lon.values)
    got = flood.rolling_features(R)
    assert all(np.array_equal(got[k], want[k]) for k in want)

    t = len(dy) - 1
    X = flood.feature_table(got, flood.history_counts(d, inv), d, dy, t)
    dd = dy[t].day_of_year
    assert X.msin.iloc[0] == pytest.approx(np.sin(2 * np.pi * dd / 365.25)) and X.mcos.iloc[0] == pytest.approx(np.cos(2 * np.pi * dd / 365.25))
    assert list(X.columns) == ["rain1", "rain3", "rain7", "rain14", "rain30", "hist", "lat", "lon", "msin", "mcos"]


def test_history_counts_use_names_and_only_events_before_2021():
    d, inv = districts_frame(), inventory_frame()
    hist = flood.history_counts(d, inv)
    # Beta/State One: 10-07-2019 counts; 01-02-2022 is after 2021 and the bad date is dropped.
    # Gamma/State Two: 05-08-2020 counts, and the 'Location' fallback row (2020-01-01) counts too.
    # 'Alpha' appears in two states, so the state-less lookup is ambiguous but the (state, name) key is exact.
    assert hist.tolist() == [0.0, 1.0, 2.0, 0.0]


def test_an_unambiguous_name_matches_even_with_a_different_state_spelling():
    d = districts_frame()
    inv = pd.DataFrame({"Start Date": ["01-01-2019"], "Districts": ["Beta"], "Location": [None], "State": ["Unknown State"]})
    assert flood.history_counts(d, inv).tolist() == [0.0, 1.0, 0.0, 0.0]


def test_resolve_day_index(grid):
    days = grid[2]
    assert flood.resolve_day_index(days, None) == 59
    assert flood.resolve_day_index(days, "2021-03-10") == 9
    assert flood.resolve_day_index(days, "2030-01-01") == 59
    with pytest.raises(ValueError):
        flood.resolve_day_index(days, "2020-01-01")


def test_to_level_cutoffs():
    lv = pd.Series(to_level(np.arange(1, 101) / 100)).value_counts().to_dict()
    assert lv == {"low": 50, "medium": 30, "high": 15, "severe": 5}
    assert set(to_level([0, 0, 0])) == {"low"} and set(to_level([0.1, 0.2, 0.3])) == {"low"}   # too few positive scores


def test_cache_roundtrip(tmp_path, grid):
    flood.save_grid(tmp_path / "g.npz", *grid)
    lats, lons, days, g = flood.load_grid(tmp_path / "g.npz")
    assert np.array_equal(g, grid[3]) and days.equals(grid[2]) and np.array_equal(lats, grid[0])


def test_score_all_orders_features_by_the_models_own_list(tmp_path, grid):
    train_tiny_model(tmp_path / "m.joblib")
    art = artifacts.load_artifact(tmp_path / "m.joblib", "flood")
    d = districts_frame()
    la, lo, dy, g = grid
    feat = flood.rolling_features(flood.district_series(g, la, lo, d.lat, d.lon))
    table, X, t = flood.score_all(art, d, feat, flood.history_counts(d, inventory_frame()), dy)
    assert len(table) == 4 and t == 59 and table.weather_date.iloc[0] == "2021-04-29"
    assert table.risk_score.between(0, 1).all() and set(table.risk_level) <= {"low", "medium", "high", "severe"}
    manual = art.model.predict_proba(X[FEATURES])[:, 1].round(4)
    assert np.array_equal(table.risk_score.values, manual)


# ---- artifacts ----
def test_artifact_loads_and_reports_version(tmp_path):
    train_tiny_model(tmp_path / "m.joblib")
    art = artifacts.load_artifact(tmp_path / "m.joblib", "flood", allowed_root=tmp_path)
    assert art.features == tuple(FEATURES) and len(art.version) == 12 and art.sha256.startswith(art.version)


def test_hash_mismatch_is_refused_before_unpickling(tmp_path, monkeypatch):
    train_tiny_model(tmp_path / "m.joblib")
    monkeypatch.setattr(joblib, "load", lambda *a, **k: pytest.fail("unpickled a file whose hash did not match"))
    with pytest.raises(ValueError, match="registered hash"):
        artifacts.load_artifact(tmp_path / "m.joblib", "flood", expected_sha256="0" * 12)


def test_file_outside_the_allowed_folder_is_refused(tmp_path):
    train_tiny_model(tmp_path / "m.joblib")
    (tmp_path / "models").mkdir()
    with pytest.raises(ValueError, match="outside"):
        artifacts.load_artifact(tmp_path / "m.joblib", "flood", allowed_root=tmp_path / "models")


@pytest.mark.parametrize("payload", [[1, 2, 3], {"model": object()}, {"model": object(), "features": ["a"]}])
def test_malformed_artifacts_are_rejected(tmp_path, payload):
    joblib.dump(payload, tmp_path / "bad.joblib")
    with pytest.raises(ValueError):
        artifacts.load_artifact(tmp_path / "bad.joblib", "flood")


def test_feature_count_mismatch_is_rejected(tmp_path):
    train_tiny_model(tmp_path / "m.joblib")
    obj = joblib.load(tmp_path / "m.joblib")
    joblib.dump({"model": obj["model"], "features": FEATURES[:-1]}, tmp_path / "short.joblib")
    with pytest.raises(ValueError, match="expects"):
        artifacts.load_artifact(tmp_path / "short.joblib", "flood")


def test_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        artifacts.load_artifact(tmp_path / "nope.joblib", "flood")
