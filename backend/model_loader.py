from pathlib import Path

import joblib
import numpy as np

MODEL_DIR = Path(__file__).resolve().parent.parent / "models"
SIZES = ("small", "medium", "large")


class ModelManager:
    def __init__(self, model_dir=MODEL_DIR):
        self.model_dir = Path(model_dir)
        self.models = {}

    def load_all(self):
        self.models = {}
        for p in sorted(self.model_dir.glob("*.joblib")):
            try:
                self.models[p.stem] = joblib.load(p)
            except Exception as e:  # bozuk dosya tüm servisi düşürmesin
                print(f"[uyarı] {p.name} yüklenemedi: {e}")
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
        X = np.asarray([features_list], dtype=float)
        proba = model.predict_proba(X)[0]
        classes = list(model.classes_)
        p1 = float(proba[classes.index(1)]) if 1 in classes else 0.0
        return int(p1 >= 0.5), p1


model_manager = ModelManager()
