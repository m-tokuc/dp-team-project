"""Temporary synthetic data + dummy model generator (overwritten by real files later)."""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from faker import Faker
from sklearn.ensemble import RandomForestClassifier

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
FEATURES = ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
            "Insulin", "BMI", "DiabetesPedigreeFunction", "Age"]
SIZES = {"small": 100, "medium": 250, "large": 500}
# epsilon -> (max_depth, min_samples_leaf): smaller epsilon = less memorisation
DP_EPS = {10.0: (6, 3), 5.0: (5, 5), 2.0: (4, 8), 1.0: (3, 12), 0.5: (2, 20)}
SEED = 42


def make_data(n=1000):
    rng = np.random.default_rng(SEED)
    df = pd.DataFrame({
        "Pregnancies": rng.poisson(3.8, n).clip(0, 17),
        "Glucose": rng.normal(120, 32, n).clip(40, 200).round(),
        "BloodPressure": rng.normal(69, 19, n).clip(24, 122).round(),
        "SkinThickness": rng.normal(21, 15, n).clip(0, 99).round(),
        "Insulin": rng.gamma(1.5, 55, n).clip(0, 846).round(),
        "BMI": rng.normal(32, 7, n).clip(18, 67).round(1),
        "DiabetesPedigreeFunction": rng.gamma(2, 0.24, n).clip(0.08, 2.42).round(3),
        "Age": (21 + rng.gamma(2, 6, n)).clip(21, 81).round(),
    })
    z = (0.035 * (df.Glucose - 120) + 0.06 * (df.BMI - 32) + 0.02 * (df.Age - 33)
         + 0.8 * (df.DiabetesPedigreeFunction - 0.47) - 0.6 + rng.normal(0, 1.0, n))
    df["Outcome"] = (z > 0).astype(int)
    fake = Faker("en_US")
    Faker.seed(SEED)
    df["PatientID"] = [f"AGU-{i:04d}" for i in range(1, n + 1)]
    df["FullName"] = [fake.name() for _ in range(n)]
    member = np.zeros(n, dtype=int)
    member[rng.permutation(n)[: n // 2]] = 1
    df["IsMember"] = member
    return df[["PatientID", "FullName"] + FEATURES + ["Outcome", "IsMember"]]


def main():
    DATA_DIR.mkdir(exist_ok=True)
    MODEL_DIR.mkdir(exist_ok=True)
    df = make_data()
    df.to_csv(DATA_DIR / "sample_patients.csv", index=False)
    members = df[df.IsMember == 1]
    count = 0
    for size, n_members in SIZES.items():
        train = members.iloc[:n_members]
        X, y = train[FEATURES].values, train["Outcome"].values
        specs = {"normal": dict(max_depth=None), "tuned": dict(max_depth=4)}
        for eps, (depth, leaf) in DP_EPS.items():
            specs[f"dp_eps_{eps}"] = dict(max_depth=depth, min_samples_leaf=leaf)
        for name, params in specs.items():
            clf = RandomForestClassifier(n_estimators=100, random_state=SEED, **params)
            clf.fit(X, y)
            joblib.dump(clf, MODEL_DIR / f"{size}_{name}.joblib")
            count += 1
    print(f"data/sample_patients.csv written ({len(df)} rows), {count} models saved.")


if __name__ == "__main__":
    main()
