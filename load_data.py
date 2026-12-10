"""Shared model input loader. Excludes demo metadata and applies fixed bounds."""

import json
from pathlib import Path
import pandas as pd


def load_model_data(csv_path, schema_path=None):
    """Return X (21 ordered features) and y; use for every model variant."""
    if schema_path is None:
        schema_path = Path(__file__).resolve().parent / "data" / "model_schema.json"
    schema = json.loads(Path(schema_path).read_text(encoding="utf-8"))
    frame = pd.read_csv(csv_path)
    features = schema["feature_columns"]
    required = features + [schema["target"]]
    if not set(required).issubset(frame.columns):
        raise ValueError("The CSV is missing required model columns.")
    numeric = frame[required].apply(pd.to_numeric, errors="raise")
    if numeric.isna().any().any():
        raise ValueError("Model input contains missing values.")
    if not numeric[schema["target"]].isin(schema["classes"]).all():
        raise ValueError("Unexpected target class.")
    X = numeric[features].copy()
    for name, (lower, upper) in schema["feature_bounds"].items():
        X[name] = X[name].clip(lower, upper)
    return X, numeric[schema["target"]].astype("int64")
