"""Temporary placeholder models trained on Role 1's real CDC splits.

Real models from Role 2 (normal/tuned) and Role 3 (DP) overwrite these files with the same names.
Hospital sizes: small = 500, medium = 2,000, large = 10,000 members (data/splits/<n>/members.csv).
"""
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
SCHEMA = json.loads((DATA_DIR / "model_schema.json").read_text(encoding="utf-8"))
FEATURES = SCHEMA["feature_columns"]
TARGET = SCHEMA["target"]
SIZES = {"small": 500, "medium": 2000, "large": 10000}
# epsilon -> (max_depth, min_samples_leaf): placeholder only, NOT real differential privacy
DP_EPS = {10.0: (8, 5), 5.0: (6, 10), 2.0: (5, 20), 1.0: (4, 40), 0.5: (3, 80)}
SEED = 42


def load_members(n):
    df = pd.read_csv(DATA_DIR / "splits" / str(n) / "members.csv", encoding="utf-8-sig")
    X = df[FEATURES].copy()
    for name, (lo, hi) in SCHEMA["feature_bounds"].items():
        X[name] = X[name].clip(lo, hi)
    return X, df[TARGET].astype(int)


def main():
    MODEL_DIR.mkdir(exist_ok=True)
    count = 0
    for size, n in SIZES.items():
        X, y = load_members(n)
        specs = {"normal": dict(max_depth=None), "tuned": dict(max_depth=6, min_samples_leaf=10)}
        for eps, (depth, leaf) in DP_EPS.items():
            specs[f"dp_eps_{eps}"] = dict(max_depth=depth, min_samples_leaf=leaf)
        for name, params in specs.items():
            clf = RandomForestClassifier(n_estimators=50, random_state=SEED, n_jobs=-1, **params)
            clf.fit(X, y)
            joblib.dump(clf, MODEL_DIR / f"{size}_{name}.joblib", compress=3)
            count += 1
        print(f"{size}: trained on {n} members")
    print(f"{count} placeholder models saved to models/.")


if __name__ == "__main__":
    main()
