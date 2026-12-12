"""Role 4 — Full Membership Inference Attack Benchmark Runner.

Runs Threshold Attack, Shadow Model Attack (5 shadow hospitals), TPR @ 1% FPR,
Heuristic API Defense Comparison, and Subgroup Leakage Analysis across all 30
real hospital models trained by Role 2 and Role 3.

Run from the repository root:
    python attacks/run_attacks.py
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from attacks.mia import (  # noqa: E402
    evaluate_single_patient,
    naive_defense_analysis,
    predict_safe,
    shadow_attack,
    subgroup_leakage_analysis,
    threshold_attack,
)
from load_data import load_model_data  # noqa: E402

warnings.filterwarnings("ignore")

SIZES = {"small": 500, "medium": 2000, "large": 10000}
EPSILONS = [10.0, 5.0, 2.0, 1.0, 0.5, 0.1, 0.05, 0.01]
MODEL_DIR = ROOT / "models"
SPLIT_DIR = ROOT / "data" / "splits"
SHADOW_POOL_PATH = ROOT / "data" / "shadow_pool.csv"
RESULTS_DIR = ROOT / "results"


def discover_models_for_size(size_name: str) -> list[tuple[str, str, str, Path]]:
    """Return ordered list of (variant_key, display_label, epsilon_str, path) for one hospital size."""
    specs = [
        ("normal", "Normal (Unprotected)", "inf", MODEL_DIR / f"{size_name}_normal.joblib"),
        ("tuned", "Tuned (Regularized)", "inf", MODEL_DIR / f"{size_name}_tuned.joblib"),
    ]
    for eps in EPSILONS:
        specs.append((f"dp_eps_{eps}", f"DP (eps={eps})", str(eps), MODEL_DIR / f"{size_name}_dp_eps_{eps}.joblib"))
    return [s for s in specs if s[3].is_file()]


def plot_privacy_utility(df: pd.DataFrame, out_path: Path) -> None:
    """Generate 2-panel Privacy vs Utility chart across hospital sizes and epsilon values."""
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=180)
    palette = {"small": "#881337", "medium": "#0B4F6C", "large": "#0F766E"}
    markers = {"small": "o", "medium": "s", "large": "^"}

    order = ["normal", "tuned"] + [f"dp_eps_{e}" for e in EPSILONS]
    x_labels = ["Normal", "Tuned"] + [f"ε={e:g}" for e in EPSILONS]
    x_pos = np.arange(len(order))

    for size_name, n in SIZES.items():
        sub = df[df["hospital_size"] == size_name].set_index("model_variant")
        auc_vals = [sub.loc[k, "threshold_auc"] if k in sub.index else np.nan for k in order]
        acc_vals = [sub.loc[k, "test_accuracy"] * 100.0 if k in sub.index else np.nan for k in order]

        label = f"{size_name.capitalize()} ({n:,})"
        axes[0].plot(x_pos, auc_vals, marker=markers[size_name], linewidth=2.2, label=label, color=palette[size_name])
        axes[1].plot(x_pos, acc_vals, marker=markers[size_name], linewidth=2.2, label=label, color=palette[size_name])

    axes[0].axhline(0.50, color="#6E6E73", linestyle="--", linewidth=1.3, label="Random Guess (0.50)")
    axes[0].set_title("Membership Inference Attack AUC (Lower = More Private)", fontsize=11, fontweight="bold")
    axes[0].set_ylabel("Threshold Attack ROC AUC")
    axes[0].set_xticks(x_pos)
    axes[0].set_xticklabels(x_labels, rotation=35, ha="right", fontsize=9)
    axes[0].set_ylim(0.45, 0.90)
    axes[0].grid(True, alpha=0.25)
    axes[0].legend(frameon=True, fontsize=9)

    axes[1].set_title("Model Utility: Test Accuracy on Non-Members (Higher = Better)", fontsize=11, fontweight="bold")
    axes[1].set_ylabel("Test Accuracy (%)")
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels(x_labels, rotation=35, ha="right", fontsize=9)
    axes[1].set_ylim(45, 80)
    axes[1].grid(True, alpha=0.25)
    axes[1].legend(frameon=True, fontsize=9)

    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_naive_vs_dp(naive_df: pd.DataFrame, dp1_auc: float, dp05_auc: float, out_path: Path) -> None:
    """Bar chart comparing heuristic API defenses against Differential Privacy on Medium hospital."""
    med = naive_df[naive_df["hospital_size"] == "medium"].copy()
    labels = list(med["defense_mode"]) + ["DP (ε=1.0)", "DP (ε=0.5)"]
    values = list(med["threshold_auc"]) + [dp1_auc, dp05_auc]
    colors = ["#881337", "#9F1239", "#BE123C", "#B45309", "#D97706", "#0E8A9E", "#0F766E"]

    fig, ax = plt.subplots(figsize=(9.5, 4.8), dpi=180)
    bars = ax.barh(labels[::-1], values[::-1], color=colors[::-1], height=0.58)
    ax.axvline(0.50, color="#1D1D1F", linestyle="--", linewidth=1.3, label="Random Guess (0.50)")
    ax.set_xlim(0.40, 0.92)
    ax.set_xlabel("Threshold Attack ROC AUC")
    ax.set_title("Heuristic API Output Defenses vs. Differential Privacy (Medium Hospital, N=2,000)", fontsize=11, fontweight="bold")
    ax.grid(True, axis="x", alpha=0.25)

    for bar, val in zip(bars, values[::-1]):
        ax.text(val + 0.008, bar.get_y() + bar.get_height() / 2, f"{val:.4f}", va="center", fontsize=9.5, fontweight="bold")

    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_subgroup_leakage(age_normal: pd.DataFrame, age_dp: pd.DataFrame, out_path: Path) -> None:
    """Compare Age subgroup membership leakage on Medium hospital: Normal vs DP (eps=1.0)."""
    merged = age_normal.merge(age_dp, on="group_value", suffixes=("_normal", "_dp"))
    x = np.arange(len(merged))
    w = 0.38

    fig, ax = plt.subplots(figsize=(10.5, 4.6), dpi=180)
    ax.bar(x - w / 2, merged["threshold_auc_normal"], width=w, label="Normal (Unprotected)", color="#881337")
    ax.bar(x + w / 2, merged["threshold_auc_dp"], width=w, label="DP (ε=1.0)", color="#0E8A9E")
    ax.axhline(0.50, color="#1D1D1F", linestyle="--", linewidth=1.2, label="Random Guess (0.50)")

    ax.set_xticks(x)
    ax.set_xticklabels([f"Age {int(v)}" for v in merged["group_value"]], fontsize=9)
    ax.set_ylim(0.40, 0.95)
    ax.set_ylabel("Threshold Attack ROC AUC")
    ax.set_title("Subgroup Privacy Leakage by BRFSS Age Bracket (Medium Hospital, N=2,000)", fontsize=11, fontweight="bold")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend()
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    RESULTS_DIR.mkdir(exist_ok=True)
    print("Loading Role 1 shadow pool...")
    X_pool, y_pool = load_model_data(SHADOW_POOL_PATH)
    shadow_pool_xy = (X_pool, y_pool)
    print(f"  shadow_pool: {len(X_pool):,} records")

    attack_rows = []
    naive_rows = []

    for size_name, n in SIZES.items():
        mem_path = SPLIT_DIR / str(n) / "members.csv"
        non_path = SPLIT_DIR / str(n) / "nonmembers.csv"
        X_mem, y_mem = load_model_data(mem_path)
        X_non, y_non = load_model_data(non_path)
        mem_xy = (X_mem, y_mem)
        non_xy = (X_non, y_non)

        models = discover_models_for_size(size_name)
        print(f"\n=== Auditing {size_name} hospital (N={n:,}, {len(models)} models) ===")

        for variant_key, display_label, eps_str, model_path in models:
            model = joblib.load(model_path)

            train_acc = float(accuracy_score(y_mem, predict_safe(model, X_mem)))
            test_acc = float(accuracy_score(y_non, predict_safe(model, X_non)))

            thresh_det = threshold_attack(model, mem_xy, non_xy, return_details=True)
            shadow_det = shadow_attack(
                model,
                mem_xy,
                non_xy,
                shadow_pool=shadow_pool_xy,
                n_shadows=5,
                shadow_size=2000,
                random_state=42,
                return_details=True,
            )

            attack_rows.append({
                "hospital_size": size_name,
                "train_patients": n,
                "model_name": f"{size_name}_{variant_key}",
                "model_variant": variant_key,
                "display_label": display_label,
                "epsilon": eps_str,
                "train_accuracy": round(train_acc, 4),
                "test_accuracy": round(test_acc, 4),
                "overfit_gap": round(train_acc - test_acc, 4),
                "threshold_auc": round(thresh_det["auc"], 4),
                "shadow_auc": round(shadow_det["auc"], 4),
                "threshold_acc": round(thresh_det["accuracy"], 4),
                "shadow_acc": round(shadow_det["accuracy"], 4),
                "tpr_at_1fpr": round(thresh_det["tpr_at_1fpr"], 4),
                "shadow_tpr_at_1fpr": round(shadow_det["tpr_at_1fpr"], 4),
                "member_mean_conf": round(thresh_det["member_mean_conf"], 4),
                "nonmember_mean_conf": round(thresh_det["nonmember_mean_conf"], 4),
            })

            print(
                f"  {variant_key:<14} | train={train_acc:.4f} test={test_acc:.4f} "
                f"| thresh_AUC={thresh_det['auc']:.4f} shadow_AUC={shadow_det['auc']:.4f} "
                f"| TPR@1%FPR={thresh_det['tpr_at_1fpr']:.4f}"
            )

            if variant_key == "normal":
                ndf = naive_defense_analysis(model, mem_xy, non_xy)
                ndf.insert(0, "hospital_size", size_name)
                ndf.insert(1, "train_patients", n)
                naive_rows.append(ndf)

    attack_df = pd.DataFrame(attack_rows)
    attack_csv = RESULTS_DIR / "attack_results.csv"
    attack_df.to_csv(attack_csv, index=False)

    naive_df = pd.concat(naive_rows, ignore_index=True)
    naive_csv = RESULTS_DIR / "naive_defense_results.csv"
    naive_df.to_csv(naive_csv, index=False)

    # Extra Goal #1: Subgroup analysis on Medium hospital (Normal vs DP eps=1.0)
    print("\n=== Running Subgroup Leakage Analysis (Medium Hospital, N=2,000) ===")
    mem_med_df = pd.read_csv(SPLIT_DIR / "2000" / "members.csv")
    non_med_df = pd.read_csv(SPLIT_DIR / "2000" / "nonmembers.csv")
    med_normal = joblib.load(MODEL_DIR / "medium_normal.joblib")
    med_dp1 = joblib.load(MODEL_DIR / "medium_dp_eps_1.0.joblib")

    age_normal = subgroup_leakage_analysis(med_normal, mem_med_df, non_med_df, group_col="Age")
    age_dp = subgroup_leakage_analysis(med_dp1, mem_med_df, non_med_df, group_col="Age")
    age_combined = age_normal.merge(
        age_dp[["group_value", "threshold_auc", "tpr_at_1fpr"]],
        on="group_value",
        suffixes=("_normal", "_dp_eps1"),
    )
    age_combined.to_csv(RESULTS_DIR / "subgroup_leakage_age.csv", index=False)

    inc_normal = subgroup_leakage_analysis(med_normal, mem_med_df, non_med_df, group_col="Income")
    inc_dp = subgroup_leakage_analysis(med_dp1, mem_med_df, non_med_df, group_col="Income")
    inc_combined = inc_normal.merge(
        inc_dp[["group_value", "threshold_auc", "tpr_at_1fpr"]],
        on="group_value",
        suffixes=("_normal", "_dp_eps1"),
    )
    inc_combined.to_csv(RESULTS_DIR / "subgroup_leakage_income.csv", index=False)

    diab_normal = subgroup_leakage_analysis(med_normal, mem_med_df, non_med_df, group_col="Diabetes_binary")
    diab_dp = subgroup_leakage_analysis(med_dp1, mem_med_df, non_med_df, group_col="Diabetes_binary")
    diab_combined = diab_normal.merge(
        diab_dp[["group_value", "threshold_auc", "tpr_at_1fpr"]],
        on="group_value",
        suffixes=("_normal", "_dp_eps1"),
    )
    diab_combined.to_csv(RESULTS_DIR / "subgroup_leakage_diabetes.csv", index=False)

    # Single-patient audit example (Medium hospital, first real synthetic member)
    example = evaluate_single_patient(med_normal, med_dp1, mem_med_df.iloc[[0]], is_member=True, threshold=0.70)
    print("\n=== Single-Patient Case Study (Medium Hospital) ===")
    for k, v in example.items():
        print(f"  {k}: {v}")

    # Generate figures
    print("\n=== Generating Figures ===")
    plot_privacy_utility(attack_df, RESULTS_DIR / "fig_mia_privacy_utility.png")
    med_dp1_auc = float(attack_df.query("hospital_size == 'medium' and model_variant == 'dp_eps_1.0'")["threshold_auc"].iloc[0])
    med_dp05_auc = float(attack_df.query("hospital_size == 'medium' and model_variant == 'dp_eps_0.5'")["threshold_auc"].iloc[0])
    plot_naive_vs_dp(naive_df, med_dp1_auc, med_dp05_auc, RESULTS_DIR / "fig_naive_vs_dp.png")
    plot_subgroup_leakage(age_normal, age_dp, RESULTS_DIR / "fig_subgroup_leakage.png")

    print(f"\nDone! Saved:")
    print(f"  - {attack_csv.relative_to(ROOT)}")
    print(f"  - {naive_csv.relative_to(ROOT)}")
    print(f"  - results/subgroup_leakage_{{age,income,diabetes}}.csv")
    print(f"  - results/fig_{{mia_privacy_utility,naive_vs_dp,subgroup_leakage}}.png")


if __name__ == "__main__":
    main()
