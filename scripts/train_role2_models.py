"""Train and evaluate the six Role 2 RandomForest models.

Writes only models/{small,medium,large}_{normal,tuned}.joblib and
results/role2_model_metrics.csv. Never reads or writes dp_eps_*.joblib files.

Tuned hyperparameters below are provisional. They match the placeholder
settings in scripts/create_dummy_models.py until the team confirms them.
"""

import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from load_data import load_model_data

# Provisional tuned parameters: same depth and leaf size as the dummy script.
N_ESTIMATORS = 50
RANDOM_STATE = 42
TUNED_MAX_DEPTH = 6
TUNED_MIN_SAMPLES_LEAF = 10
EXPECTED_FEATURE_COUNT = 21
BINARY_LABELS = {0, 1}

SIZES = {"small": 500, "medium": 2000, "large": 10000}
VARIANTS = ("normal", "tuned")
MODEL_DIR = ROOT / "models"
METRICS_PATH = ROOT / "results" / "role2_model_metrics.csv"
ALLOWED_MODEL_NAMES = {
    f"{size}_{variant}.joblib" for size in SIZES for variant in VARIANTS
}


def dataset_paths():
    """Return (size, record_count, members_path, nonmembers_path) for each hospital size."""
    rows = []
    for size, record_count in SIZES.items():
        split_dir = ROOT / "data" / "splits" / str(record_count)
        rows.append(
            (size, record_count, split_dir / "members.csv", split_dir / "nonmembers.csv")
        )
    return rows


def require_datasets(datasets):
    """Stop before any training if a required split file is missing."""
    missing = []
    for _size, _record_count, members_path, nonmembers_path in datasets:
        for path in (members_path, nonmembers_path):
            if not path.is_file():
                missing.append(str(path))
    if missing:
        joined = "\n".join(missing)
        raise FileNotFoundError(f"Required dataset files are missing:\n{joined}")


def validate_xy(X, y, reference_columns=None):
    """Check 21 columns, binary labels, and optional column-order equality."""
    columns = list(X.columns)
    if len(columns) != EXPECTED_FEATURE_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_FEATURE_COUNT} feature columns, found {len(columns)}."
        )
    labels = set(pd.unique(y))
    if not labels <= BINARY_LABELS:
        raise ValueError(f"Target labels must be only 0 and 1, found {sorted(labels)}.")
    if reference_columns is not None and columns != list(reference_columns):
        raise ValueError(
            "Member and non-member feature columns differ or are in a different order."
        )
    return columns


def build_classifier(variant):
    """Build one provisional Role 2 forest. Does not construct any DP model."""
    if variant == "normal":
        return RandomForestClassifier(
            n_estimators=N_ESTIMATORS,
            random_state=RANDOM_STATE,
        )
    if variant == "tuned":
        return RandomForestClassifier(
            n_estimators=N_ESTIMATORS,
            max_depth=TUNED_MAX_DEPTH,
            min_samples_leaf=TUNED_MIN_SAMPLES_LEAF,
            random_state=RANDOM_STATE,
        )
    raise ValueError(f"Unknown Role 2 variant: {variant}")


def require_predict_proba(model):
    """Reject estimators that cannot return class probabilities."""
    predict_proba = getattr(model, "predict_proba", None)
    if not callable(predict_proba):
        raise TypeError("Trained model does not support predict_proba().")


def positive_class_scores(model, X):
    """Return P(class = 1) from predict_proba, or zeros if class 1 is absent."""
    require_predict_proba(model)
    probabilities = model.predict_proba(X)
    classes = list(model.classes_)
    if 1 not in classes:
        return [0.0] * len(X)
    return probabilities[:, classes.index(1)]


def safe_roc_auc(y_true, scores):
    """Return ROC-AUC, or NaN when the labels contain only one class."""
    if len(set(y_true)) < 2:
        return float("nan")
    try:
        return float(roc_auc_score(y_true, scores))
    except ValueError:
        return float("nan")


def evaluate_split(model, X, y):
    """Score one dataset. Precision, recall, and F1 use zero_division=0."""
    y_true = y.to_numpy()
    y_pred = model.predict(X)
    scores = positive_class_scores(model, X)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": safe_roc_auc(y_true, scores),
    }


def role2_model_path(size, variant):
    """Resolve one of the six allowed outputs and refuse every DP filename."""
    filename = f"{size}_{variant}.joblib"
    if "dp_eps_" in filename or filename not in ALLOWED_MODEL_NAMES:
        raise RuntimeError(f"Refusing to write a non-Role-2 model file: {filename}")
    path = (MODEL_DIR / filename).resolve()
    if path.parent != MODEL_DIR.resolve():
        raise RuntimeError(f"Refusing to write outside models/: {path}")
    return path


def save_role2_model(model, size, variant):
    """Dump one Role 2 model. The allow-list excludes every dp_eps_*.joblib name."""
    path = role2_model_path(size, variant)
    joblib.dump(model, path)
    return path


def metric_row(size, variant, split_name, n_records, metrics):
    """One results-table row for a model and an evaluation split."""
    return {
        "model_name": f"{size}_{variant}",
        "hospital_size": size,
        "variant": variant,
        "evaluation_split": split_name,
        "n_records": n_records,
        "accuracy": metrics["accuracy"],
        "precision": metrics["precision"],
        "recall": metrics["recall"],
        "f1_score": metrics["f1_score"],
        "roc_auc": metrics["roc_auc"],
    }


def print_metric_line(row):
    """Print one evaluation line. NaN ROC-AUC is shown as n/a."""
    roc_auc = row["roc_auc"]
    roc_text = "n/a" if pd.isna(roc_auc) else f"{roc_auc:.4f}"
    print(
        f"  {row['evaluation_split']}: "
        f"n={row['n_records']} "
        f"accuracy={row['accuracy']:.4f} "
        f"precision={row['precision']:.4f} "
        f"recall={row['recall']:.4f} "
        f"f1={row['f1_score']:.4f} "
        f"roc_auc={roc_text}"
    )


def print_summary(metrics_frame):
    """Print a short table of all six models after training and evaluation."""
    print("\nRole 2 summary")
    for model_name, group in metrics_frame.groupby("model_name", sort=False):
        parts = []
        for _, row in group.iterrows():
            roc_text = "n/a" if pd.isna(row["roc_auc"]) else f"{row['roc_auc']:.4f}"
            parts.append(
                f"{row['evaluation_split']} accuracy={row['accuracy']:.4f} "
                f"f1={row['f1_score']:.4f} roc_auc={roc_text}"
            )
        print(f"{model_name}: " + " | ".join(parts))


def main():
    """Validate splits, train six forests on members only, then evaluate both splits."""
    datasets = dataset_paths()
    require_datasets(datasets)
    print("All six member and non-member datasets exist.")

    metric_rows = []
    for size, record_count, members_path, nonmembers_path in datasets:
        print(f"\nLoading {size} ({record_count} records per split)")
        X_members, y_members = load_model_data(members_path)
        X_nonmembers, y_nonmembers = load_model_data(nonmembers_path)
        member_columns = validate_xy(X_members, y_members)
        validate_xy(X_nonmembers, y_nonmembers, reference_columns=member_columns)
        print(f"  features={len(member_columns)} in loader order; labels are binary.")

        for variant in VARIANTS:
            print(f"Training {size}_{variant} on {members_path.name} only")
            model = build_classifier(variant)
            model.fit(X_members, y_members)
            require_predict_proba(model)
            saved_path = save_role2_model(model, size, variant)
            print(f"  saved {saved_path.name}")

            evaluations = (
                ("members", X_members, y_members),
                ("nonmembers", X_nonmembers, y_nonmembers),
            )
            for split_name, X_eval, y_eval in evaluations:
                metrics = evaluate_split(model, X_eval, y_eval)
                row = metric_row(size, variant, split_name, len(X_eval), metrics)
                metric_rows.append(row)
                print_metric_line(row)

    metrics_frame = pd.DataFrame(metric_rows)
    metrics_frame.to_csv(METRICS_PATH, index=False)
    print(f"\nWrote {METRICS_PATH.relative_to(ROOT)}")
    print_summary(metrics_frame)


if __name__ == "__main__":
    main()
