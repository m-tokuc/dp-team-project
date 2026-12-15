# AGU Hospital — Diabetes Risk API & Privacy Audit Lab

A group project demonstrating a **Membership Inference Attack (MIA)** against a hospital's diabetes
risk prediction service, and a **Differential Privacy (DP)** defence.

## Overview
A hospital trains a diabetes risk model on its clinic's patients and exposes it as a public API.
The database is never exposed, but standard models tend to overfit and answer with abnormally high
confidence on their training records. An attacker who holds a person's health values can query the
API and infer: *"this person is a patient of this hospital."*

The project:
1. Demonstrates the leak live on realistic (synthetic, de-identified) hospital data.
2. Measures how the leak changes across three hospital sizes (small / medium / large).
3. Shows that output-level mitigations (hiding probabilities, rounding) do not close the leak. A
   regularised (tuned) model reduces it on average but gives no formal guarantee, while DP training
   (ε from 10 down to 0.01) bounds the influence of every individual record.

## Architecture
```
Streamlit (frontend/app.py) --HTTP--> FastAPI (backend/main.py) --> models/*.joblib
                                                  └--> SQLite audit log (backend/logs.db)
```

## Repository layout and ownership
| Folder | Owner | Contents |
|---|---|---|
| `data/` | Role 1 – Data | CDC BRFSS 2015 data, `model_schema.json`, per-size member / non-member splits, shadow pool |
| `models/` | Role 2 – Model, Role 3 – DP | `.joblib` models |
| `attacks/` | Role 4 – Attack | threshold and shadow-model attack scripts |
| `backend/` | Role 5 – Application | FastAPI service + SQLite logging |
| `frontend/` | Role 5 – Application | Streamlit dashboard |
| `scripts/` | Role 5 – Application | `create_dummy_models.py` |
| `results/` | Everyone | figures and tables |

## Conventions (important)
**Dataset:** CDC Diabetes Health Indicators (BRFSS 2015, 50/50 split), target `Diabetes_binary`.
The single source of truth for features and bounds is [`data/model_schema.json`](data/model_schema.json).

**Hospital sizes** (training members = `data/splits/<n>/members.csv`, held-out = `nonmembers.csv`):

| Size key | Members | Non-members |
|---|---|---|
| `small` | 500 | 500 |
| `medium` | 2,000 | 2,000 |
| `large` | 10,000 | 10,000 |

**Model file naming (30 models loaded automatically):**
`models/{small|medium|large}_{normal|tuned|dp_eps_10.0|dp_eps_5.0|dp_eps_2.0|dp_eps_1.0|dp_eps_0.5|dp_eps_0.1|dp_eps_0.05|dp_eps_0.01}.joblib`

Models must be scikit-learn compatible (`predict_proba`, classes `0/1`) and trained on these **21 features in this exact order**
(use `load_data.load_model_data()`; never train on `record_id`, `synthetic_name`, `synthetic_id`, `synthetic_city`):

```
HighBP, HighChol, CholCheck, BMI, Smoker, Stroke, HeartDiseaseorAttack, PhysActivity, Fruits, Veggies,
HvyAlcoholConsump, AnyHealthcare, NoDocbcCost, GenHlth, MentHlth, PhysHlth, DiffWalk, Sex, Age, Education, Income
```

Coding: binary features are `0/1`; `BMI` in `[0, 100]` (project clipping policy, also applied by the API);
`GenHlth` 1–5 (1 = excellent); `MentHlth`, `PhysHlth` 0–30 days; `Sex` 0 = female, 1 = male;
`Age` 1–13 (5-year groups, 1 = 18–24, 13 = 80+); `Education` 1–6; `Income` 1–8. See `data/data_dictionary.csv`.

Models may be trained on a pandas DataFrame (named columns) or a NumPy array; the API handles both.

The dashboard's membership audit uses the same split files as ground truth, so attacks in the UI are
evaluated against the real training set of each hospital size.

## Setup and run
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
uvicorn backend.main:app --reload         # Terminal 1 (API on :8000, docs at /docs)
streamlit run frontend/app.py             # Terminal 2 (dashboard)
```
Real models from Role 2 (`normal`, `tuned`) and Role 3 (`diffprivlib` DP models across 8 ε budgets) are already included in `models/`.
They require **scikit-learn 1.5.2**. Do **not** run `scripts/create_dummy_models.py`: it overwrites the real models with non-private placeholders.

## Role 1: data preparation and ethics

The complete Role 1 handoff is documented in [`README_ROLE1.md`](README_ROLE1.md). It includes the
validated BRFSS data, synthetic demo identities, disjoint member/non-member splits for 500, 2,000
and 10,000 records, the shadow pool, k-anonymity results, and the Data and Ethics report.

To reproduce the Role 1 outputs:

```bash
python prepare_data.py
```

## API
Endpoints: `GET /health`, `GET /models`, `POST /predict`, `POST /predict_batch`, `GET /logs?limit=50`.

Response modes for `POST /predict`:
- `full_probability` — returns the class-1 probability (rounded to 4 decimals)
- `rounded_risk` — returns `Low Risk` (< 0.4), `Moderate Risk` (0.4–0.7) or `High Risk` (> 0.7)
- `label_only` — returns only the 0/1 prediction

```bash
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d '{
  "hospital_size": "medium", "model_type": "dp_eps_1.0", "response_mode": "full_probability",
  "features": {"HighBP": 1, "HighChol": 1, "CholCheck": 1, "BMI": 31, "Smoker": 0, "Stroke": 0,
               "HeartDiseaseorAttack": 0, "PhysActivity": 1, "Fruits": 1, "Veggies": 1,
               "HvyAlcoholConsump": 0, "AnyHealthcare": 1, "NoDocbcCost": 0, "GenHlth": 3,
               "MentHlth": 0, "PhysHlth": 5, "DiffWalk": 0, "Sex": 1, "Age": 9,
               "Education": 5, "Income": 6}}'
```
```json
{"hospital_size":"medium","model_type":"dp_eps_1.0","response_mode":"full_probability",
 "prediction":1,"probability":0.5812,"risk_label":null}
```
Unknown models return HTTP 404 (`Model not found: <size>_<type>`). Out-of-range feature values return
HTTP 422 (bounds from `model_schema.json`). Every request is logged to SQLite.
