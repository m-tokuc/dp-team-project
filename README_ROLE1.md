# Role 1: Data preparation and ethics

All source code, generated labels and report text are in English.

## Run on Windows in VS Code

Open this extracted folder in VS Code. If it is a new folder, create the environment:

```powershell
python -m venv .venv
```

Install the two required packages and run the entire pipeline:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe prepare_data.py
```

The original input is already in `data/`. Do not replace `data_check.py` with a partial code fragment. Each Python file is complete.

## Files delivered to the team

| File | Purpose |
| --- | --- |
| `data/diabetes_clean.csv` | Validated data, with exact duplicate rows removed |
| `data/data_dictionary.csv` | Definitions, value codes and source links for 22 columns |
| `data/synthetic_dataset.csv` | Clean data plus fictional demo identities |
| `data/splits/500/members.csv` | 500 training members |
| `data/splits/500/nonmembers.csv` | 500 comparison nonmembers |
| `data/splits/2000/members.csv` | 2,000 training members |
| `data/splits/2000/nonmembers.csv` | 2,000 comparison nonmembers |
| `data/splits/10000/members.csv` | 10,000 training members |
| `data/splits/10000/nonmembers.csv` | 10,000 comparison nonmembers |
| `data/shadow_pool.csv` | All 44,057 remaining records |
| `data/model_schema.json` | Ordered 21 feature names, target and fixed model bounds |
| `results/overlap_checks.csv` | All 21 pairwise disjointness checks |
| `results/split_summary.csv` | Split sizes and target proportions |
| `results/split_manifest.json` | Seed, package versions, input hash and split policy |
| `results/k_anonymity_summary.csv` | Small-group record counts and percentages |
| `results/equivalence_classes.csv` | All observed quasi-identifier combinations and sizes |
| `reports/data_and_ethics.txt` | Editable report section for the final group report |
| `reports/data_and_ethics.html` | Formatted report; open in a browser to print/save as PDF |

The full data_check output also includes `validation_checks.csv`, `column_profile.csv`, `class_distribution.csv` and `data_check_summary.json` in `results/`.

## Model handoff (Roles 2, 3 and 4)

```python
from load_data import load_model_data

X_train, y_train = load_model_data("data/splits/2000/members.csv")
X_test, y_test = load_model_data("data/splits/2000/nonmembers.csv")
```

`X_train` and `X_test` contain exactly 21 ordered features. Never train on record_id, synthetic_name, synthetic_id or synthetic_city. Never use membership labels as model inputs. The file a record belongs to supplies membership ground truth for attack evaluation.

The same record never occurs in two of the six target groups or in shadow_pool. Hospital sizes are independent samples, not nested samples. Partitioning is stratified by target class, with seed 42, and preserves approximately the clean distribution. Reuse these frozen files across all model variants.

Five non-overlapping shadow experiments of 2,000 members and 2,000 nonmembers each need 20,000 records. The 44,057-row pool is large enough. Role 4 must perform its own shadow-train/attack-test allocations within that pool.

### Differential privacy bounds

Use `data/model_schema.json`, not the observed extrema in column_profile.csv. Feature bounds follow the documented codes. BMI uses an explicit project clipping policy of [0, 100]; this is not a biological limit or a range estimated from the training data. `load_data.py` applies the same clipping to every model variant. On the supplied CSV, all BMI values already fall within this interval, so no values change.

```python
import json
import numpy as np

schema = json.load(open("data/model_schema.json", encoding="utf-8"))
bounds = (np.array(schema["lower_bounds"]), np.array(schema["upper_bounds"]))
classes = schema["classes"]
```

Role 3 must configure any further public classes, feature transformations and privacy accounting required by the chosen DP estimator. Scaling, if used, must have a documented privacy treatment and the bounds must be transformed consistently. Data-dependent duplicate removal and the released descriptive tables are not automatically part of a DP guarantee; state whether the guarantee applies to training conditional on the prepared dataset. Do not claim that this public-data demo makes every pipeline output differentially private.

## k-anonymity interpretation

Quasi-identifiers: Age, Sex, Income, Education. These are the 4-column detailed task definition. City and fictional names are not included. On the full clean dataset there are 1,054 equivalence classes, 75 singleton records (0.1086%) and 398 records in groups smaller than 5 (0.5763%). The latter includes the 75 singletons. The minimum group size is 1, so the table does not satisfy 5-anonymity for these quasi-identifiers. Uniqueness is within this dataset, not proof of real-world identification. Rerun the analysis for other released subsets.

## Reproduce and share

Keep the raw input, seed 42 and pinned package versions unchanged. The manifest records the input SHA-256. Faker values can change with package versions. Synthetic identity codes start with SYN- and are not government-issued numbers. This metadata is for a fictional demonstration; the medical survey features are real public survey data.

After the group's Role 5 creates a repository, add this folder's Python files, requirements.txt, data/, results/, reports/ and README.md to it. Exclude .venv and __pycache__. Do not replace other team members' requirements files or source code without merging the dependencies and files. GitHub upload is pending: no group repository has been provided. TEAM_MESSAGE.txt is a draft for you to share; it has not been sent.

## Sources

- Alex Teboul, Diabetes Health Indicators Dataset: https://www.kaggle.com/datasets/alexteboul/diabetes-health-indicators-dataset
- CDC, 2015 BRFSS Survey Data and Documentation: https://www.cdc.gov/brfss/annual_data/annual_2015.html
- CDC, 2015 Codebook: https://www.cdc.gov/brfss/annual_data/2015/pdf/codebook15_llcp.pdf
- UCI, CDC Diabetes Health Indicators: https://archive.ics.uci.edu/dataset/891/cdc+diabetes+health+indicators
- Sweeney (2002), k-anonymity: https://dataprivacylab.org/dataprivacy/projects/kanonymity/kanonymity.pdf
- Faker documentation: https://faker.readthedocs.io/en/master/
