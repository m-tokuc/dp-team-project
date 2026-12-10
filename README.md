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
3. Shows that heuristic mitigations (hiding probabilities, rounding, regularised models) do not close
   the leak, while DP training (ε ∈ {10, 5, 2, 1, 0.5}) provides a formal guarantee.

## Architecture
```
Streamlit (frontend/app.py) --HTTP--> FastAPI (backend/main.py) --> models/*.joblib
                                                  └--> SQLite audit log (backend/logs.db)
```

## Repository layout and ownership
| Folder | Owner | Contents |
|---|---|---|
| `data/` | Role 1 – Data | `sample_patients.csv` and per-size member / non-member CSVs |
| `models/` | Role 2 – Model, Role 3 – DP | `.joblib` models |
| `attacks/` | Role 4 – Attack | threshold and shadow-model attack scripts |
| `backend/` | Role 5 – Application | FastAPI service + SQLite logging |
| `frontend/` | Role 5 – Application | Streamlit dashboard |
| `scripts/` | Role 5 – Application | `create_dummy_models.py` |
| `results/` | Everyone | figures and tables |

## Conventions (important)
**Model file naming:**
`models/{small|medium|large}_{normal|tuned|dp_eps_10.0|dp_eps_5.0|dp_eps_2.0|dp_eps_1.0|dp_eps_0.5}.joblib`

Models must be scikit-learn compatible (`predict_proba`) and trained with this **exact feature order**:
`Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin, BMI, DiabetesPedigreeFunction, Age`

**`data/sample_patients.csv` columns:** `PatientID` (`AGU-XXXX`), `FullName`, the 8 features, `Outcome`, `IsMember`.

In the demo, the ground-truth members of a hospital size are the first N rows with `IsMember == 1`
(small 100, medium 250, large 500). If per-size CSVs are provided, update the selection in `frontend/app.py`.

## Setup and run
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/create_dummy_models.py     # temporary synthetic data + 21 dummy models
uvicorn backend.main:app --reload         # Terminal 1 (API on :8000, docs at /docs)
streamlit run frontend/app.py             # Terminal 2 (dashboard)
```
Drop real models into `models/` and restart the API; they are picked up automatically.

## Role 1: data preparation and ethics

The complete Role 1 handoff is documented in [`README_ROLE1.md`](README_ROLE1.md). It includes the
validated BRFSS data, synthetic demo identities, disjoint member/non-member splits for 500, 2,000
and 10,000 records, the shadow pool, k-anonymity results, and the Data and Ethics report.

To reproduce the Role 1 outputs:

```bash
python prepare_data.py
```

## API
Endpoints: `GET /health`, `GET /models`, `POST /predict`, `GET /logs?limit=50`.

Response modes for `POST /predict`:
- `full_probability` — returns the class-1 probability (rounded to 4 decimals)
- `rounded_risk` — returns `Low Risk` (< 0.4), `Moderate Risk` (0.4–0.7) or `High Risk` (> 0.7)
- `label_only` — returns only the 0/1 prediction

```bash
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d '{
  "hospital_size": "medium", "model_type": "dp_eps_1.0", "response_mode": "full_probability",
  "features": {"Pregnancies": 2, "Glucose": 130, "BloodPressure": 70, "SkinThickness": 20,
               "Insulin": 80, "BMI": 30.5, "DiabetesPedigreeFunction": 0.5, "Age": 40}}'
```
```json
{"hospital_size":"medium","model_type":"dp_eps_1.0","response_mode":"full_probability",
 "prediction":1,"probability":0.5812,"risk_label":null}
```
Unknown models return HTTP 404 (`Model not found: <size>_<type>`). Every request is logged to SQLite.
