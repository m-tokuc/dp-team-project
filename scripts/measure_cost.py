"""Base vs private cost table for the medium hospital (2,000 patients).

Run from the repo root, inside the project's .venv (Python 3.12, scikit-learn 1.5.2):
    python scripts/measure_cost.py
"""
import json
import pickle
import sys
from pathlib import Path
import time
import warnings

import joblib
import numpy as np
from diffprivlib.models import RandomForestClassifier as DPRandomForest
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from load_data import load_model_data  # noqa: E402

warnings.filterwarnings("ignore")
SCHEMA = "data/model_schema.json"
schema = json.load(open(SCHEMA))
features = schema["feature_columns"]
bounds = (np.array([schema["feature_bounds"][f][0] for f in features], float),
          np.array([schema["feature_bounds"][f][1] for f in features], float))

X_in, y_in = load_model_data("data/splits/2000/members.csv", SCHEMA)
X_out, y_out = load_model_data("data/splits/2000/nonmembers.csv", SCHEMA)
X_in, X_out = X_in.to_numpy(float), X_out.to_numpy(float)
y_in, y_out = y_in.to_numpy(), y_out.to_numpy()

print(f"{'model':12} {'acc':>6} {'F1':>6} {'ROC':>6} {'train s':>8} {'pred ms':>8} {'size KB':>8}")
for name in ["normal", "tuned", "dp_eps_1.0"]:
    model = joblib.load(f"models/medium_{name}.joblib")
    if name.startswith("dp"):
        make = lambda: DPRandomForest(epsilon=1.0, bounds=bounds, classes=schema["classes"], random_state=42)
    else:
        make = lambda: RandomForestClassifier(**model.get_params())
    train_times = []
    for _ in range(3):
        t = time.perf_counter(); make().fit(X_in, y_in); train_times.append(time.perf_counter() - t)
    pred_times = []
    for _ in range(20):
        t = time.perf_counter(); model.predict_proba(X_out[:1]); pred_times.append(time.perf_counter() - t)
    p = model.predict_proba(X_out)[:, 1]
    pred = model.predict(X_out)
    print(f"{name:12} {accuracy_score(y_out, pred):6.3f} {f1_score(y_out, pred):6.3f} {roc_auc_score(y_out, p):6.3f} "
          f"{np.median(train_times):8.3f} {1000 * np.median(pred_times):8.2f} {len(pickle.dumps(model)) / 1024:8.0f}")
