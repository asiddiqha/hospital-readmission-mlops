# Hospital Readmission Prediction: End-to-End MLOps Pipeline

[![ci](https://github.com/asiddiqha/hospital-readmission-mlops/actions/workflows/ci.yml/badge.svg)](https://github.com/asiddiqha/hospital-readmission-mlops/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11-blue)
![MLflow](https://img.shields.io/badge/MLflow-3.1-0194E2)
![Docker](https://img.shields.io/badge/Docker-ready-2496ED)

Predicts whether a diabetic inpatient will be readmitted within 30 days, so care teams can prioritise follow-up at discharge. The project covers the full lifecycle: data validation, model development, experiment tracking, a model registry with a promotion gate, a containerised API, CI, drift monitoring with automated retraining, and a Streamlit front end.

Built as the capstone for the Executive PG Programme in Applied AI and Agentic AI (IIIT Bangalore and upGrad), on the public [Diabetes 130-US Hospitals](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008) dataset (101,766 encounters).

![Streamlit UI scoring a high-risk patient](screenshots/streamlit_high_risk_result.png)

## Results

| Stage | Outcome |
|---|---|
| Data | 101,766 encounters reduced to 69,973 (first encounter per patient, expired and hospice discharges removed); 8.97% positive; stratified 60/20/20 split |
| Model selection (validation ROC-AUC) | Logistic Regression 0.652 · XGBoost untuned 0.644 · **XGBoost tuned 0.662 (selected)** |
| Held-out test (used once) | ROC-AUC 0.649 · PR-AUC 0.181 · recall 0.537 · precision 0.140 |
| Registry | `readmission_classifier` with version tags, a promotion gate on validation ROC-AUC, and a `@production` alias |
| Monitoring | Prediction PSI 0.348 on a simulated shifted batch, 6 of 39 features drifted; the PSI trigger fired, so the model was retrained, registered as version 2 and promoted |
| CI | pytest (3 tests) and a Docker build on every push |

A ROC-AUC around 0.65 is typical for this dataset: 30-day readmission depends heavily on what happens after discharge, which the encounter data does not capture. At the 0.50 threshold, the model catches about half of readmissions while flagging roughly a third of patients. That trade-off is set out in the report, so the threshold can be tuned to a care team's capacity.

## How it works

```
diabetic_data.csv
   │  validate, clean, engineer features
   ▼
sklearn Pipeline (ColumnTransformer + model)
   │  train Logistic Regression and XGBoost, log both to MLflow
   ▼
MLflow Registry ── promotion gate ──► @production alias
   │
   ▼
FastAPI (/health, /predict) ──► Docker image ──► GitHub Actions CI
   │                                   ▲
   ▼                                   │
Streamlit UI              Evidently + PSI drift check ──► retrain ──► new version
```

## Screenshots

| MLflow runs | Model Registry |
|---|---|
| ![MLflow runs](screenshots/mlflow_runs.png) | ![MLflow registry](screenshots/mlflow_registry.png) |

| FastAPI docs | Docker run and API calls |
|---|---|
| ![Swagger](screenshots/fastapi_swagger_docs.png) | ![Docker run](screenshots/docker_run.png) |

| GitHub Actions | Streamlit (low-risk patient) |
|---|---|
| ![CI green](screenshots/github_actions_green.png) | ![Streamlit low risk](screenshots/streamlit_low_risk_result.png) |

## Tech stack

- **Modelling:** pandas, scikit-learn, XGBoost, imbalanced-learn
- **Tracking and registry:** MLflow (SQLite backend, aliases, version tags)
- **Serving:** FastAPI, Uvicorn, Pydantic validation
- **Packaging and CI:** Docker, GitHub Actions, pytest
- **Monitoring:** Evidently, Population Stability Index, JSON governance log
- **UI:** Streamlit

## Repository layout

```
├── Data_Preparation.ipynb                  # validation, cleaning, EDA, features, splits
├── Model_Development_and_Tracking.ipynb    # models, MLflow tracking, registry
├── Operations_Monitoring_and_Evidence.ipynb# API, Docker, CI, drift, retraining
├── Hospital_Readmission_MLOps_Report.pdf   # full write-up with evidence
├── app.py                                  # FastAPI service
├── streamlit_app.py                        # front end that calls the API
├── config.py                               # paths, features, model parameters
├── src/
│   ├── data_prep.py      # cleaning and feature engineering
│   ├── train.py          # training, MLflow logging, registration, promotion gate
│   ├── evaluate.py       # imbalance-aware metrics
│   ├── monitoring.py     # Evidently report and PSI
│   ├── retrain.py        # retraining trigger and governance record
│   └── generate_current_batch.py
├── tests/test_app.py     # API smoke tests run in CI
├── artifacts/            # trained pipeline, metrics, drift outputs, prediction log
├── Dockerfile
└── .github/workflows/ci.yml
```

## Run it

Python 3.11. On macOS, install the XGBoost runtime first with `brew install libomp`.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

**API**

```bash
uvicorn app:app --port 8000
curl http://localhost:8000/health
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" \
  -d '{"features": {"age": 75, "time_in_hospital": 8, "number_inpatient": 3, "discharge_disposition_id": 3}}'
```

`POST /predict` accepts any subset of the input features; missing fields are imputed by the fitted pipeline, and malformed requests return 422.

**Docker**

```bash
docker build -t readmission-api .
docker run -d -p 8000:8000 --name readmission readmission-api
```

**Streamlit UI** (with the API running)

```bash
pip install -r requirements-ui.txt
streamlit run streamlit_app.py    # http://localhost:8501
```

**MLflow UI**

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001
```

**Tests**

```bash
pytest -q
```

The notebooks are committed fully executed, so every result above can be read without re-running them. To reproduce from scratch, run them in order: data preparation, model development, then operations.

## Design notes

- **No leakage across visits:** only the first encounter per patient is kept, and patients who died or went to hospice are removed, since they cannot be readmitted.
- **Test set used once:** model choice and tuning use the validation split only.
- **Imbalance:** handled with class weights (`class_weight='balanced'`, `scale_pos_weight`) rather than resampling, and judged on ROC-AUC, PR-AUC and recall, not accuracy.
- **Safe promotion:** a new version only takes the `@production` alias if its validation ROC-AUC is at least as good as the current one.
- **UI stays thin:** Streamlit never loads the model. It calls the API, so validation and prediction logging live in one place.
