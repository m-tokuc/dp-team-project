"""Role 4 — Membership Inference Attacks (Threshold & Shadow Model).

Evaluates privacy leakage on hospital diabetes models trained in Role 2
(models/{size}_{normal,tuned}.joblib) and Role 3 (models/{size}_dp_eps_{eps}.joblib)
using Role 1's disjoint splits (data/splits/{500,2000,10000}) and shadow pool
(data/shadow_pool.csv).

All feature extraction and fixed-bound clipping follow data/model_schema.json
via the shared load_data.py helper. Synthetic identity metadata (record_id,
synthetic_name, synthetic_id, synthetic_city) is never passed to models.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score, roc_curve

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from load_data import load_model_data  # noqa: E402

SCHEMA_PATH = ROOT / "data" / "model_schema.json"
DEFAULT_SHADOW_POOL = ROOT / "data" / "shadow_pool.csv"

# Cache trained shadow attack classifiers across repeated model evaluations
_SHADOW_CACHE: dict[tuple[Any, ...], LogisticRegression] = {}


def _load_schema() -> dict[str, Any]:
    return json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))


def extract_xy(data: pd.DataFrame | str | Path | tuple[pd.DataFrame, pd.Series]) -> tuple[pd.DataFrame, np.ndarray]:
    """Accept a CSV path, a full split DataFrame, or an (X, y) tuple and return clipped (X, y)."""
    if isinstance(data, tuple) and len(data) == 2:
        X, y = data
        return X, np.asarray(y, dtype=int)

    if isinstance(data, (str, Path)):
        X, y = load_model_data(data, SCHEMA_PATH)
        return X, y.to_numpy(dtype=int)

    if isinstance(data, pd.DataFrame):
        schema = _load_schema()
        features = schema["feature_columns"]
        target = schema["target"]
        X = data[features].apply(pd.to_numeric, errors="raise").copy()
        for col, (lo, hi) in schema["feature_bounds"].items():
            X[col] = X[col].clip(lo, hi)
        y = pd.to_numeric(data[target], errors="raise").to_numpy(dtype=int)
        return X, y

    raise TypeError(f"Unsupported input type for extract_xy: {type(data)}")


def predict_proba_safe(model: Any, X: pd.DataFrame | np.ndarray) -> np.ndarray:
    """Call model.predict_proba handling both DataFrame-trained (Role 2) and NumPy-trained (Role 3 DP) models."""
    is_dp = "diffprivlib" in model.__class__.__module__
    if is_dp:
        X_in = X.to_numpy(dtype=float) if isinstance(X, pd.DataFrame) else np.asarray(X, dtype=float)
        return np.asarray(model.predict_proba(X_in), dtype=float)

    try:
        return np.asarray(model.predict_proba(X), dtype=float)
    except Exception:
        X_in = X.to_numpy(dtype=float) if isinstance(X, pd.DataFrame) else np.asarray(X, dtype=float)
        return np.asarray(model.predict_proba(X_in), dtype=float)


def predict_safe(model: Any, X: pd.DataFrame | np.ndarray) -> np.ndarray:
    """Call model.predict handling both DataFrame-trained and NumPy-trained models."""
    is_dp = "diffprivlib" in model.__class__.__module__
    if is_dp:
        X_in = X.to_numpy(dtype=float) if isinstance(X, pd.DataFrame) else np.asarray(X, dtype=float)
        return np.asarray(model.predict(X_in), dtype=int)

    try:
        return np.asarray(model.predict(X), dtype=int)
    except Exception:
        X_in = X.to_numpy(dtype=float) if isinstance(X, pd.DataFrame) else np.asarray(X, dtype=float)
        return np.asarray(model.predict(X_in), dtype=int)


def true_class_confidence(model: Any, X: pd.DataFrame, y: np.ndarray) -> np.ndarray:
    """Return P_model(y = y_true | x) for each sample."""
    probs = predict_proba_safe(model, X)
    classes = list(getattr(model, "classes_", [0, 1]))
    col_indices = np.array([classes.index(int(label)) for label in y])
    return probs[np.arange(len(y)), col_indices]


def tpr_at_fpr(y_true: np.ndarray, y_score: np.ndarray, target_fpr: float = 0.01) -> float:
    """Compute True Positive Rate at a low False Positive Rate (e.g., 1% FPR, Carlini et al. 2022)."""
    fpr, tpr, _ = roc_curve(y_true, y_score)
    valid = fpr <= target_fpr
    if not np.any(valid):
        return 0.0
    return float(np.max(tpr[valid]))


# =============================================================================
# 1. Threshold Membership Inference Attack
# =============================================================================
def threshold_attack(
    model: Any,
    members: pd.DataFrame | str | Path | tuple[pd.DataFrame, pd.Series],
    nonmembers: pd.DataFrame | str | Path | tuple[pd.DataFrame, pd.Series],
    return_details: bool = False,
) -> float | dict[str, Any]:
    """Threshold-based Membership Inference Attack.

    Scores each individual by the target model's predicted probability on their
    true diabetes label: s(x, y) = P_model(y | x). Evaluates distinguishability
    between training members (1) and held-out non-members (0) via ROC AUC.
    """
    X_mem, y_mem = extract_xy(members)
    X_non, y_non = extract_xy(nonmembers)

    scores_mem = true_class_confidence(model, X_mem, y_mem)
    scores_non = true_class_confidence(model, X_non, y_non)

    y_membership = np.concatenate([np.ones(len(scores_mem), dtype=int), np.zeros(len(scores_non), dtype=int)])
    attack_scores = np.concatenate([scores_mem, scores_non])

    auc = float(roc_auc_score(y_membership, attack_scores))
    if not return_details:
        return auc

    fpr, tpr, thresholds = roc_curve(y_membership, attack_scores)
    best_idx = int(np.argmax(tpr - fpr))
    best_threshold = float(thresholds[best_idx])
    preds = (attack_scores >= best_threshold).astype(int)

    return {
        "auc": auc,
        "accuracy": float(accuracy_score(y_membership, preds)),
        "tpr_at_1fpr": tpr_at_fpr(y_membership, attack_scores, target_fpr=0.01),
        "best_threshold": best_threshold,
        "member_mean_conf": float(np.mean(scores_mem)),
        "nonmember_mean_conf": float(np.mean(scores_non)),
        "y_membership": y_membership,
        "attack_scores": attack_scores,
    }


# =============================================================================
# 2. Shadow Model Membership Inference Attack (Shokri et al., 2017)
# =============================================================================
def _extract_attack_features(model: Any, X: pd.DataFrame, y: np.ndarray) -> np.ndarray:
    """Build 6-feature meta-vector from target/shadow model outputs."""
    probs = predict_proba_safe(model, X)
    eps = 1e-12
    probs_clipped = np.clip(probs, eps, 1.0 - eps)

    classes = list(getattr(model, "classes_", [0, 1]))
    col_indices = np.array([classes.index(int(label)) for label in y])

    p_true = probs_clipped[np.arange(len(y)), col_indices]
    p_wrong = 1.0 - p_true
    loss = -np.log(p_true)
    entropy = -np.sum(probs_clipped * np.log(probs_clipped), axis=1)
    is_correct = (np.argmax(probs, axis=1) == col_indices).astype(float)

    return np.column_stack([p_true, p_wrong, loss, entropy, y.astype(float), is_correct])


def shadow_attack(
    model: Any,
    members: pd.DataFrame | str | Path | tuple[pd.DataFrame, pd.Series],
    nonmembers: pd.DataFrame | str | Path | tuple[pd.DataFrame, pd.Series],
    shadow_pool: pd.DataFrame | str | Path | None = None,
    n_shadows: int = 5,
    shadow_size: int = 2000,
    random_state: int = 42,
    return_details: bool = False,
) -> float | dict[str, Any]:
    """Shadow Model Membership Inference Attack (Shokri et al., 2017).

    Trains `n_shadows` (default 5) shadow hospital models on disjoint subsets of
    `data/shadow_pool.csv` (each with `shadow_size` in + `shadow_size` out),
    collects their output distributions to train a LogisticRegression attack
    meta-classifier, and evaluates it on the real target hospital model.
    """
    if shadow_pool is None:
        shadow_pool = DEFAULT_SHADOW_POOL

    X_pool, y_pool = extract_xy(shadow_pool)

    model_name = model.__class__.__name__
    is_dp = "diffprivlib" in model.__class__.__module__
    max_depth = None if is_dp else getattr(model, "max_depth", None)
    min_leaf = None if is_dp else getattr(model, "min_samples_leaf", None)
    n_est = 50 if is_dp else getattr(model, "n_estimators", 50)

    cache_key = (model_name, is_dp, max_depth, min_leaf, n_est, n_shadows, shadow_size, random_state, len(X_pool))

    if cache_key in _SHADOW_CACHE:
        attack_clf = _SHADOW_CACHE[cache_key]
    else:
        attack_X_parts = []
        attack_y_parts = []

        rng = np.random.default_rng(random_state)
        total_needed = min(2 * shadow_size, len(X_pool))
        half = total_needed // 2

        for i in range(n_shadows):
            seed = random_state + i * 100
            idx = rng.choice(len(X_pool), size=total_needed, replace=False)
            in_idx, out_idx = idx[:half], idx[half:]

            X_in, y_in = X_pool.iloc[in_idx], y_pool[in_idx]
            X_out, y_out = X_pool.iloc[out_idx], y_pool[out_idx]

            if "LogisticRegression" in model_name:
                shadow_model = LogisticRegression(max_iter=1000, random_state=seed)
            elif "RandomForest" in model_name and not is_dp:
                try:
                    shadow_model = clone(model)
                    if hasattr(shadow_model, "random_state"):
                        shadow_model.set_params(random_state=seed)
                    if hasattr(shadow_model, "n_jobs"):
                        shadow_model.set_params(n_jobs=1)
                except Exception:
                    shadow_model = RandomForestClassifier(n_estimators=50, random_state=seed, n_jobs=1)
            else:
                shadow_model = RandomForestClassifier(n_estimators=50, random_state=seed, n_jobs=1)

            shadow_model.fit(X_in, y_in)

            attack_X_parts.append(_extract_attack_features(shadow_model, X_in, y_in))
            attack_X_parts.append(_extract_attack_features(shadow_model, X_out, y_out))
            attack_y_parts.append(np.ones(len(X_in), dtype=int))
            attack_y_parts.append(np.zeros(len(X_out), dtype=int))

        X_attack_train = np.vstack(attack_X_parts)
        y_attack_train = np.concatenate(attack_y_parts)

        attack_clf = LogisticRegression(max_iter=1000, random_state=random_state)
        attack_clf.fit(X_attack_train, y_attack_train)
        _SHADOW_CACHE[cache_key] = attack_clf

    X_mem, y_mem = extract_xy(members)
    X_non, y_non = extract_xy(nonmembers)

    X_target = np.vstack([
        _extract_attack_features(model, X_mem, y_mem),
        _extract_attack_features(model, X_non, y_non),
    ])
    y_membership = np.concatenate([np.ones(len(X_mem), dtype=int), np.zeros(len(X_non), dtype=int)])

    membership_probs = attack_clf.predict_proba(X_target)[:, 1]
    auc = float(roc_auc_score(y_membership, membership_probs))

    if not return_details:
        return auc

    preds = attack_clf.predict(X_target)
    return {
        "auc": auc,
        "accuracy": float(accuracy_score(y_membership, preds)),
        "tpr_at_1fpr": tpr_at_fpr(y_membership, membership_probs, target_fpr=0.01),
        "attack_model": attack_clf,
        "y_membership": y_membership,
        "attack_scores": membership_probs,
    }


# =============================================================================
# 3. Extra Goal #2: Heuristic ("Cheap") API Defenses vs Differential Privacy
# =============================================================================
def naive_defense_analysis(
    model: Any,
    members: pd.DataFrame | str | Path | tuple[pd.DataFrame, pd.Series],
    nonmembers: pd.DataFrame | str | Path | tuple[pd.DataFrame, pd.Series],
) -> pd.DataFrame:
    """Compare heuristic API output restrictions (matching backend/main.py response modes).

    Evaluates:
    - full_probability (exact)
    - Probability rounding (2 decimal places, 1 decimal place)
    - rounded_risk (Role 5 API tiers: Low < 0.4, Moderate 0.4-0.7, High > 0.7)
    - label_only (Role 5 API binary 0/1 output only)
    """
    X_mem, y_mem = extract_xy(members)
    X_non, y_non = extract_xy(nonmembers)

    probs_mem = predict_proba_safe(model, X_mem)
    probs_non = predict_proba_safe(model, X_non)

    s_mem = true_class_confidence(model, X_mem, y_mem)
    s_non = true_class_confidence(model, X_non, y_non)

    y_membership = np.concatenate([np.ones(len(s_mem), dtype=int), np.zeros(len(s_non), dtype=int)])
    raw_scores = np.concatenate([s_mem, s_non])

    # Role 5 API rounded_risk mode: Low (<0.4 -> 0.2), Moderate (0.4-0.7 -> 0.55), High (>0.7 -> 0.85)
    p1_all = np.concatenate([probs_mem[:, 1], probs_non[:, 1]])
    y_all = np.concatenate([y_mem, y_non])
    tier_p1 = np.where(p1_all < 0.4, 0.2, np.where(p1_all <= 0.7, 0.55, 0.85))
    rounded_risk_scores = np.where(y_all == 1, tier_p1, 1.0 - tier_p1)

    # Role 5 API label_only mode: attacker only sees if prediction == true label
    label_only_scores = (raw_scores >= 0.5).astype(float)

    defenses = [
        ("full_probability (Exact)", raw_scores),
        ("Rounding (2 Decimals, 0.01)", np.round(raw_scores, 2)),
        ("Rounding (1 Decimal, 0.1)", np.round(raw_scores, 1)),
        ("rounded_risk (3 Risk Tiers)", rounded_risk_scores),
        ("label_only (Binary 0/1 Only)", label_only_scores),
    ]

    rows = []
    for name, score in defenses:
        rows.append({
            "defense_mode": name,
            "threshold_auc": round(float(roc_auc_score(y_membership, score)), 4),
            "tpr_at_1fpr": round(tpr_at_fpr(y_membership, score, target_fpr=0.01), 4),
        })
    return pd.DataFrame(rows)


# =============================================================================
# 4. Extra Goal #1: Subgroup Vulnerability Analysis
# =============================================================================
def subgroup_leakage_analysis(
    model: Any,
    members_df: pd.DataFrame,
    nonmembers_df: pd.DataFrame,
    group_col: str = "Age",
    min_group_size: int = 10,
) -> pd.DataFrame:
    """Measure threshold attack AUC and TPR @ 1% FPR separately across demographic subgroups."""
    common_values = sorted(set(members_df[group_col].unique()).intersection(set(nonmembers_df[group_col].unique())))
    rows = []

    for val in common_values:
        mem_sub = members_df[members_df[group_col] == val]
        non_sub = nonmembers_df[nonmembers_df[group_col] == val]
        if len(mem_sub) < min_group_size or len(non_sub) < min_group_size:
            continue

        det = threshold_attack(model, mem_sub, non_sub, return_details=True)
        rows.append({
            "group_column": group_col,
            "group_value": val,
            "n_members": len(mem_sub),
            "n_nonmembers": len(non_sub),
            "threshold_auc": round(det["auc"], 4),
            "tpr_at_1fpr": round(det["tpr_at_1fpr"], 4),
            "member_mean_conf": round(det["member_mean_conf"], 4),
            "nonmember_mean_conf": round(det["nonmember_mean_conf"], 4),
        })

    return pd.DataFrame(rows)


# =============================================================================
# 5. Single-Patient Audit Helper (Role 5 Streamlit Integration)
# =============================================================================
def evaluate_single_patient(
    normal_model: Any,
    dp_model: Any,
    patient_row: pd.DataFrame | pd.Series,
    is_member: bool | None = None,
    threshold: float = 0.70,
) -> dict[str, Any]:
    """Evaluate a single synthetic patient record on both Normal and DP models."""
    patient_df = patient_row.to_frame().T if isinstance(patient_row, pd.Series) else patient_row.iloc[[0]]
    X_p, y_p = extract_xy(patient_df)

    conf_normal = float(true_class_confidence(normal_model, X_p, y_p)[0])
    conf_dp = float(true_class_confidence(dp_model, X_p, y_p)[0])

    name = patient_df["synthetic_name"].iloc[0] if "synthetic_name" in patient_df.columns else "Unknown"
    record_id = patient_df["record_id"].iloc[0] if "record_id" in patient_df.columns else "N/A"

    return {
        "record_id": record_id,
        "synthetic_name": name,
        "true_diabetes": int(y_p[0]),
        "ground_truth_member": is_member,
        "threshold": threshold,
        "normal_confidence": round(conf_normal, 4),
        "normal_attack_decision": "Member" if conf_normal >= threshold else "Non-Member",
        "dp_confidence": round(conf_dp, 4),
        "dp_attack_decision": "Member" if conf_dp >= threshold else "Non-Member",
    }


# Turkish function name aliases for backwards compatibility with project spec
esik_saldirisi = threshold_attack
shadow_saldirisi = shadow_attack
