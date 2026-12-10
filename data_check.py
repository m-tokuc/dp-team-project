r"""Inspect, validate and clean the BRFSS diabetes dataset for Role 1.

Run from the project folder:
    .\.venv\Scripts\python.exe data_check.py

Dependency: pandas
The original CSV is never modified. All code and output labels are English.
"""

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import pandas as pd


RAW_FILENAME = "diabetes_binary_5050split_health_indicators_BRFSS2015.csv"
TARGET = "Diabetes_binary"
QUASI_IDENTIFIERS = ["Age", "Sex", "Income", "Education"]
KAGGLE_URL = "https://www.kaggle.com/datasets/alexteboul/diabetes-health-indicators-dataset"
UCI_URL = "https://archive.ics.uci.edu/dataset/891/cdc+diabetes+health+indicators"
CDC_URL = "https://www.cdc.gov/brfss/annual_data/2015/pdf/codebook15_llcp.pdf"

# These are definitions of the released, recoded columns, not raw CDC codes.
# None means that this script does not assert a public upper bound for BMI.
# Observed min/max values must NOT be substituted for public DP bounds.
SCHEMA = [
    ("Diabetes_binary", 0, 1, "Diabetes status", "0=no diabetes; 1=prediabetes or diabetes"),
    ("HighBP", 0, 1, "High blood pressure", "0=no; 1=yes"),
    ("HighChol", 0, 1, "High cholesterol", "0=no; 1=yes"),
    ("CholCheck", 0, 1, "Cholesterol check within the past five years", "0=no; 1=yes"),
    ("BMI", None, None, "Body mass index (kg/m^2)", "Positive whole-number BMI in this processed CSV; DP clipping bounds must be specified separately"),
    ("Smoker", 0, 1, "Smoked at least 100 cigarettes during the lifetime", "0=no; 1=yes; does not necessarily mean a current smoker"),
    ("Stroke", 0, 1, "Ever told they had a stroke", "0=no; 1=yes"),
    ("HeartDiseaseorAttack", 0, 1, "Coronary heart disease or myocardial infarction", "0=no; 1=yes"),
    ("PhysActivity", 0, 1, "Physical activity in the past 30 days, excluding work", "0=no; 1=yes"),
    ("Fruits", 0, 1, "Consumes fruit at least once per day", "0=no; 1=yes"),
    ("Veggies", 0, 1, "Consumes vegetables at least once per day", "0=no; 1=yes"),
    ("HvyAlcoholConsump", 0, 1, "Heavy alcohol consumption", "0=no; 1=yes; more than 14 drinks/week for men or more than 7 for women under the 2015 survey definition"),
    ("AnyHealthcare", 0, 1, "Has any health care coverage", "0=no; 1=yes"),
    ("NoDocbcCost", 0, 1, "Could not see a doctor in the past 12 months because of cost", "0=no; 1=yes"),
    ("GenHlth", 1, 5, "Self-reported general health", "1=excellent; 2=very good; 3=good; 4=fair; 5=poor"),
    ("MentHlth", 0, 30, "Days of poor mental health in the past 30 days", "0-30 days"),
    ("PhysHlth", 0, 30, "Days of poor physical health in the past 30 days", "0-30 days"),
    ("DiffWalk", 0, 1, "Serious difficulty walking or climbing stairs", "0=no; 1=yes"),
    ("Sex", 0, 1, "Sex as coded in the processed dataset", "0=female; 1=male"),
    ("Age", 1, 13, "Age group, not exact age", "1=18-24; 2=25-29; 3=30-34; 4=35-39; 5=40-44; 6=45-49; 7=50-54; 8=55-59; 9=60-64; 10=65-69; 11=70-74; 12=75-79; 13=80+"),
    ("Education", 1, 6, "Highest education level", "1=none or kindergarten only; 2=grades 1-8; 3=grades 9-11; 4=grade 12 or GED; 5=college 1-3 years; 6=college 4+ years"),
    ("Income", 1, 8, "Annual household income group in US dollars", "1=<10000; 2=10000-<15000; 3=15000-<20000; 4=20000-<25000; 5=25000-<35000; 6=35000-<50000; 7=50000-<75000; 8=75000+"),
]
EXPECTED_COLUMNS = [entry[0] for entry in SCHEMA]


def save_csv(table, path):
    """Save a CSV with an encoding that Excel also handles conveniently."""
    table.to_csv(path, index=False, encoding="utf-8-sig")


def validate_data(raw):
    """Reject missing, nonnumeric, nonfinite, fractional and invalid codes."""
    if raw.empty:
        raise ValueError("The input dataset is empty.")
    missing_columns = sorted(set(EXPECTED_COLUMNS) - set(raw.columns))
    extra_columns = sorted(set(raw.columns) - set(EXPECTED_COLUMNS))
    if missing_columns or extra_columns:
        raise ValueError(
            f"Unexpected schema. Missing columns: {missing_columns}. "
            f"Extra columns: {extra_columns}. Use the original 22-column CSV."
        )

    data = raw[EXPECTED_COLUMNS].apply(pd.to_numeric, errors="coerce")
    checks = []
    for name, lower, upper, _, _ in SCHEMA:
        values = data[name]
        finite = values.map(lambda value: pd.notna(value) and math.isfinite(value))
        whole = pd.Series(False, index=values.index)
        whole.loc[finite] = values.loc[finite].mod(1).eq(0)
        valid = finite & whole
        if name == "BMI":
            valid &= values.gt(0)
        else:
            valid &= values.between(lower, upper)
        checks.append({
            "column": name,
            "missing_cells": int(raw[name].isna().sum()),
            "nonnumeric_cells": int((raw[name].notna() & values.isna()).sum()),
            "invalid_cells": int((~valid).sum()),
        })
    return data, pd.DataFrame(checks)


def class_distribution(data, stage):
    """Count both target classes without rebalancing the data."""
    counts = data[TARGET].value_counts().reindex([0, 1], fill_value=0)
    return pd.DataFrame({
        "stage": stage,
        "class": [0, 1],
        "count": counts.to_numpy(),
        "percentage": (100 * counts / len(data)).round(4).to_numpy(),
    })


def build_dictionary():
    """Keep public coding limits separate from observed dataset statistics."""
    return pd.DataFrame([
        {
            "column": name,
            "role": "target" if name == TARGET else "feature",
            "description": description,
            "coding": coding,
            "public_code_min": lower,
            "public_code_max": upper,
            "sources": f"{KAGGLE_URL}; {UCI_URL}; {CDC_URL}",
            "dp_note": (
                "No finite DP bounds supplied: choose and document public clipping bounds before DP training."
                if name == "BMI" else
                "Public coding limits for this released column; preserve feature order in model code."
            ),
        }
        for name, lower, upper, description, coding in SCHEMA
    ])


def analyze_k_anonymity(clean):
    """Measure equivalence class sizes in the cleaned dataset only."""
    groups = clean.groupby(QUASI_IDENTIFIERS, dropna=False).size().reset_index(name="group_size")
    rows = len(clean)
    unique_records = int(groups.loc[groups["group_size"].eq(1), "group_size"].sum())
    below_five = int(groups.loc[groups["group_size"].lt(5), "group_size"].sum())
    summary = pd.DataFrame([{
        "dataset": "clean_full_dataset",
        "quasi_identifiers": ", ".join(QUASI_IDENTIFIERS),
        "records": rows,
        "equivalence_classes": len(groups),
        "minimum_group_size": int(groups["group_size"].min()),
        "unique_records": unique_records,
        "unique_records_percentage": round(100 * unique_records / rows, 4),
        "records_in_groups_below_5": below_five,
        "records_in_groups_below_5_percentage": round(100 * below_five / rows, 4),
    }])
    return groups, summary


def main():
    project_root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=project_root / "data" / RAW_FILENAME)
    parser.add_argument("--output-root", type=Path, default=project_root)
    args = parser.parse_args()
    input_path = args.input.resolve()
    output_root = args.output_root.resolve()
    data_directory = output_root / "data"
    results_directory = output_root / "results"
    clean_path = data_directory / "diabetes_clean.csv"

    if not input_path.is_file():
        raise FileNotFoundError(f"Input CSV not found: {input_path}\nCheck the filename and data folder.")
    if input_path == clean_path:
        raise ValueError("The input must be the original CSV, not the clean output file.")

    raw = pd.read_csv(input_path)
    numeric, validation = validate_data(raw)
    data_directory.mkdir(parents=True, exist_ok=True)
    results_directory.mkdir(parents=True, exist_ok=True)
    save_csv(validation, results_directory / "validation_checks.csv")
    if validation["invalid_cells"].sum():
        raise ValueError("Validation failed. Review results/validation_checks.csv. No new clean dataset was saved.")

    # All fields were verified as whole numbers before converting their types.
    numeric = numeric.astype("int64")
    duplicate_count = int(numeric.duplicated().sum())
    clean = numeric.drop_duplicates().reset_index(drop=True)
    save_csv(clean, clean_path)

    distribution = pd.concat([
        class_distribution(numeric, "raw"),
        class_distribution(clean, "clean"),
    ], ignore_index=True)
    save_csv(distribution, results_directory / "class_distribution.csv")

    profile = pd.DataFrame({
        "column": EXPECTED_COLUMNS,
        "raw_dtype": [str(raw[name].dtype) for name in EXPECTED_COLUMNS],
        "clean_dtype": [str(clean[name].dtype) for name in EXPECTED_COLUMNS],
        "missing_cells": clean.isna().sum().to_numpy(),
        "unique_values": clean.nunique().to_numpy(),
        "observed_min": clean.min().to_numpy(),
        "observed_max": clean.max().to_numpy(),
    })
    save_csv(profile, results_directory / "column_profile.csv")
    save_csv(build_dictionary(), data_directory / "data_dictionary.csv")
    groups, anonymity = analyze_k_anonymity(clean)
    save_csv(groups, results_directory / "equivalence_classes.csv")
    save_csv(anonymity, results_directory / "k_anonymity_summary.csv")

    summary = {
        "input_file": str(input_path),
        "input_sha256": hashlib.sha256(input_path.read_bytes()).hexdigest(),
        "python_version": sys.version.split()[0],
        "pandas_version": pd.__version__,
        "raw_rows": len(raw),
        "columns": len(raw.columns),
        "features": len(EXPECTED_COLUMNS) - 1,
        "target": TARGET,
        "feature_order": [name for name in EXPECTED_COLUMNS if name != TARGET],
        "raw_missing_cells": int(raw.isna().sum().sum()),
        "removed_duplicate_rows": duplicate_count,
        "clean_rows": len(clean),
        "remaining_duplicates": int(clean.duplicated().sum()),
        "clean_class_distribution": class_distribution(clean, "clean").to_dict(orient="records"),
        "notes": [
            "Exact duplicate profiles were removed as required by the project; identical profiles do not prove identical people.",
            "No imputation, scaling, clipping or class rebalancing was performed.",
            "Numeric whole-number fields were saved as integers; the original CSV was not modified.",
            "Observed min/max values are descriptive statistics, not automatically valid DP bounds.",
            "BMI requires an explicitly documented finite public clipping interval before DP training.",
            "K-anonymity was measured on the cleaned full dataset using Age, Sex, Income and Education.",
            "Counts of small groups refer to records, not just the number of groups; groups below 5 include singletons.",
            "Uniqueness here concerns this dataset and these four fields, not proven identification in a population.",
            "Recompute k-anonymity for any separately released subset; these results do not certify other releases.",
        ],
        "sources": [KAGGLE_URL, UCI_URL, CDC_URL],
    }
    (results_directory / "data_check_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print("\nDATA CHECK COMPLETED")
    print(f"Raw rows: {len(raw):,}")
    print(f"Columns: {len(raw.columns)} (21 features + 1 target)")
    print(f"Missing cells: {int(raw.isna().sum().sum())}")
    print(f"Removed duplicate rows: {duplicate_count:,}")
    print(f"Clean rows: {len(clean):,}")
    print(f"Remaining duplicates: {int(clean.duplicated().sum())}")
    print("\nCLASS DISTRIBUTION")
    print(distribution.to_string(index=False))
    print("\nCOLUMN PROFILE (observed values, not DP bounds)")
    print(profile.to_string(index=False))
    print("\nK-ANONYMITY: Age + Sex + Income + Education")
    print(anonymity.to_string(index=False))
    print(f"\nClean CSV: {clean_path}")
    print(f"Data dictionary: {data_directory / 'data_dictionary.csv'}")
    print(f"Check results: {results_directory}")
    print("\nBMI: define public clipping bounds separately before DP training.")


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, ValueError, pd.errors.ParserError) as error:
        print(f"\nERROR: {error}", file=sys.stderr)
        raise SystemExit(1)
