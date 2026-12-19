"""Does the new inference code reproduce the flood scores stored by the training script?

  python -m scripts.verify_inference

Scores every district for the last weather day with the inference code and compares with
data/processed/hazards/flood_district.csv. Loads your own model file (no registry check; verification only).
"""
import sys

import numpy as np
import pandas as pd

from backend.app.services import ml_risk


def main() -> int:
    engine = ml_risk.FloodEngine.load(None)
    table, X, t = engine._table(None)
    stored = pd.read_csv(ml_risk.DISTRICTS_CSV)
    if len(stored) != len(table):
        print(f"MISMATCH: {len(stored)} stored districts vs {len(table)} scored")
        return 1
    diff = np.abs(stored.risk_score.values - table.risk_score.values)
    level_same = float((stored.risk_level.values == table.risk_level.values).mean())
    print(f"model {engine.version} | weather day used {table.weather_date.iloc[0]} | stored as_of {stored.as_of.iloc[0]}")
    print(f"districts {len(table)} | max abs score difference {diff.max():.6f} | mean {diff.mean():.6f} | "
          f"identical scores {(diff == 0).mean():.1%} | same level {level_same:.1%}")
    ok = diff.max() <= 1e-3 and level_same >= 0.99 and str(table.weather_date.iloc[0]) == str(stored.as_of.iloc[0])
    print("VERDICT:", "REPRODUCES the stored scores" if ok else "DIFFERS from the stored scores - do not trust until explained")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
