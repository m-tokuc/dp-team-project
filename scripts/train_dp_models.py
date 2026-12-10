"""Role 3 - Differential Privacy defence.

Trains a differentially private random forest (IBM diffprivlib) for every hospital size and
every epsilon, on the same member files Role 2 uses, and saves them under the repo's naming
convention so the API picks them up:

    models/{small|medium|large}_dp_eps_{eps}.joblib

small = 500, medium = 2000, large = 10000 training patients (Role 1's data/splits).
Features, feature order and the fixed DP bounds come from data/model_schema.json via
load_data.py, exactly as for Role 2's models. Bounds are never estimated from the data.

Run from the repo root:
    python scripts/train_dp_models.py

Requires scikit-learn 1.5.2: diffprivlib's random forest does not load on scikit-learn 1.6+.
"""

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from diffprivlib.models import RandomForestClassifier as DPRandomForest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from load_data import load_model_data  # noqa: E402

SCHEMA_PATH = ROOT / "data" / "model_schema.json"
SPLIT_DIR = ROOT / "data" / "splits"
MODEL_DIR = ROOT / "models"
RESULT_CSV = ROOT / "results" / "dp_results.csv"

SIZES = {"small": 500, "medium": 2000, "large": 10000}
# The five values in the repo convention, plus three smaller ones: with this model the
# accuracy barely moves between 10 and 0.5 and only drops clearly below 0.1.
EPSILONS = [10.0, 5.0, 2.0, 1.0, 0.5, 0.1, 0.05, 0.01]
SEED = 42


def dp_bounds(schema):
    features = schema["feature_columns"]
    lower = np.array([schema["feature_bounds"][f][0] for f in features], dtype=float)
    upper = np.array([schema["feature_bounds"][f][1] for f in features], dtype=float)
    return lower, upper


def main():
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    bounds = dp_bounds(schema)
    MODEL_DIR.mkdir(exist_ok=True)
    RESULT_CSV.parent.mkdir(exist_ok=True)

    rows = []
    for size_name, n in SIZES.items():
        X_in, y_in = load_model_data(SPLIT_DIR / str(n) / "members.csv", SCHEMA_PATH)
        X_out, y_out = load_model_data(SPLIT_DIR / str(n) / "nonmembers.csv", SCHEMA_PATH)
        print(f"\n=== {size_name} hospital ({len(X_in)} training patients) ===")

        for eps in EPSILONS:
            model = DPRandomForest(
                epsilon=eps, bounds=bounds, classes=schema["classes"], random_state=SEED
            )
            model.fit(X_in.to_numpy(dtype=float), y_in.to_numpy())
            out_path = MODEL_DIR / f"{size_name}_dp_eps_{eps}.joblib"
            joblib.dump(model, out_path)

            train_acc = model.score(X_in.to_numpy(dtype=float), y_in.to_numpy())
            test_acc = model.score(X_out.to_numpy(dtype=float), y_out.to_numpy())
            print(f"epsilon={eps:<5} train={train_acc:.3f}  test={test_acc:.3f}  -> {out_path.name}")
            rows.append({"hospital_size": size_name, "train_patients": n, "model": f"dp_eps_{eps}",
                         "epsilon": eps, "train_accuracy": round(train_acc, 4),
                         "test_accuracy": round(test_acc, 4)})

    pd.DataFrame(rows).to_csv(RESULT_CSV, index=False)
    print(f"\nSaved {len(rows)} models and {RESULT_CSV.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
