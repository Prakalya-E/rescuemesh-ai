"""Small synthetic stand-ins for the real flood data, shared by the ML tests."""
import numpy as np
import pandas as pd

FEATURES = ["rain1", "rain3", "rain7", "rain14", "rain30", "hist", "lat", "lon", "msin", "mcos"]


def weather_frame(days=60, start="2021-03-01", seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start, periods=days)
    rows = []
    for lat in (10.0, 10.5, 11.0):
        for lon in (70.0, 70.5, 71.0):
            for d in dates:
                rows.append((lat, lon, d.year, d.day_of_year, float(rng.gamma(0.6, 6.0))))
    frame = pd.DataFrame(rows, columns=["LAT", "LON", "YEAR", "DOY", "PRECTOTCORR"])
    frame.loc[frame.sample(5, random_state=1).index, "PRECTOTCORR"] = -999.0      # missing-value code
    return frame


def districts_frame():
    return pd.DataFrame({
        "district": ["Alpha", "Beta", "Gamma", "Alpha"],
        "state": ["S1", "S1", "S2", "S3"],
        "state_name": ["State One", "State One", "State Two", "State Three"],
        "lat": [10.05, 10.45, 10.9, 11.0], "lon": [70.1, 70.6, 70.95, 70.0],
    })


def inventory_frame():
    return pd.DataFrame({
        "Start Date": ["10-07-2019", "05-08-2020", "01-02-2022", "15-06-2018", "01-01-2020", "not a date"],
        "Districts": ["Beta", "Gamma, Alpha", "Beta", "Nowhere", None, "Beta"],
        "Location": [None, None, None, None, "Gamma", None],
        "State": ["State One", "State Two", "State One", "State One", "State Two", "State One"],
    })


def train_tiny_model(path, seed=0):
    import joblib
    from xgboost import XGBClassifier
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(300, len(FEATURES))), columns=FEATURES)
    X["rain7"] = np.abs(X["rain7"]) * 20
    y = (X["rain7"] + rng.normal(0, 3, 300) > 25).astype(int)
    model = XGBClassifier(n_estimators=20, max_depth=3, n_jobs=1).fit(X, y)
    joblib.dump({"model": model, "features": FEATURES}, path)
    return model
