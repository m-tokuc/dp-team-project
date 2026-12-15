from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .schemas import FEATURE_ORDER

MODEL_DIR = Path(__file__).resolve().parent.parent / "models"
SIZES = ("small", "medium", "large")
# Project clipping policy from data/model_schema.json (applied to every model variant)
BMI_BOUNDS = (0, 100)


class ModelManager:
    def __init__(self, model_dir=MODEL_DIR):
        self.model_dir = Path(model_dir)
        self.models = {}

    def load_all(self):
        self.models = {}
        for p in sorted(self.model_dir.glob("*.joblib")):
            try:
                self.models[p.stem] = joblib.load(p)
            except Exception as e:  # a broken file must not take the whole service down
                print(f"[warning] could not load {p.name}: {e}")
        return len(self.models)

    def list_models(self):
        out = {}
        for key in self.models:
            size, _, mtype = key.partition("_")
            out.setdefault(size, []).append(mtype)
        return out

    def predict(self, hospital_size, model_type, features_list):
        key = f"{hospital_size}_{model_type}"
        if key not in self.models:
            raise KeyError(key)
        model = self.models[key]
        values = list(features_list)
        bmi_i = FEATURE_ORDER.index("BMI")
        values[bmi_i] = min(max(values[bmi_i], BMI_BOUNDS[0]), BMI_BOUNDS[1])
        # Models trained on a DataFrame expect named columns; plain arrays otherwise.
        if hasattr(model, "feature_names_in_"):
            X = pd.DataFrame([values], columns=FEATURE_ORDER)[list(model.feature_names_in_)]
        else:
            X = np.asarray([values], dtype=float)
        proba = model.predict_proba(X)[0]
        classes = list(model.classes_)
        p1 = float(proba[classes.index(1)]) if 1 in classes else 0.0
        return int(p1 >= 0.5), p1

    def predict_batch(self, hospital_size, model_type, features_rows):
        key = f"{hospital_size}_{model_type}"
        if key not in self.models:
            raise KeyError(key)
        model = self.models[key]
        bmi_i = FEATURE_ORDER.index("BMI")
        rows = []
        for row in features_rows:
            vals = list(row)
            vals[bmi_i] = min(max(vals[bmi_i], BMI_BOUNDS[0]), BMI_BOUNDS[1])
            rows.append(vals)
        if hasattr(model, "feature_names_in_"):
            X = pd.DataFrame(rows, columns=FEATURE_ORDER)[list(model.feature_names_in_)]
        else:
            X = np.asarray(rows, dtype=float)
        proba = model.predict_proba(X)
        classes = list(model.classes_)
        if 1 in classes:
            p1s = [float(v) for v in proba[:, classes.index(1)]]
        else:
            p1s = [0.0] * len(rows)
        preds = [int(p >= 0.5) for p in p1s]
        return preds, p1s


model_manager = ModelManager()
