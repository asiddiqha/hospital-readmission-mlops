# Hospital Readmission Prediction MLOps Capstone

[![ci](https://github.com/asiddiqha/hospital-readmission-mlops/actions/workflows/ci.yml/badge.svg)](https://github.com/asiddiqha/hospital-readmission-mlops/actions/workflows/ci.yml)

A reproducible end-to-end workflow for 30-day readmission prediction on the Diabetes 130-US Hospitals dataset.

## Run locally

Use Python 3.11. On macOS, install the XGBoost OpenMP runtime first (`brew install libomp`). Then:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The supplied `diabetic_data.csv` is in `data/`. Run the notebooks in order:

1. `Data_Preparation.ipynb`
2. `Model_Development_and_Tracking.ipynb`
3. `Operations_Monitoring_and_Evidence.ipynb`

The preparation notebook loads and cleans the data, engineers features, and creates stratified splits. The model notebook fits the Logistic Regression and XGBoost pipelines, logs both runs to MLflow, selects by validation ROC-AUC, evaluates once on test, and registers/promotes the winner. The operations notebook demonstrates FastAPI, runs the API smoke tests, generates a drifted batch, monitors feature and score drift, and records any retraining decision.

Start the API after training with:

```bash
uvicorn app:app --reload
```

`GET /health` reports model availability. `POST /predict` accepts `{"features": {"column": "value"}}`; omitted/null fields are imputed by the fitted pipeline. Docker and GitHub Actions configuration are included.

## Implementation results

The included executed notebooks reflect this run:

- **Data:** 101,766 encounters -> 69,973 rows after first-encounter deduplication and removal of expired/hospice discharges; 8.97% positive; stratified 60/20/20 split.
- **Models (validation ROC-AUC):** Logistic Regression (balanced) 0.6521; XGBoost untuned 0.6443; **XGBoost tuned 0.6623 (selected)**. Tuning: depth 4, learning rate 0.03, 400 trees, `min_child_weight` 5, subsample 0.8, colsample 0.7, L2 5.
- **Held-out test (used once):** ROC-AUC 0.6486, PR-AUC 0.1811, recall 0.5371, precision 0.1402.
- **Registry:** `readmission_classifier`, `production` alias, version tags and description; a promotion gate only moves the alias if the new version's validation ROC-AUC is at least as good.
- **Monitoring:** prediction PSI 0.348, 6 of 39 features drifted (15.4%), Evidently dataset drift False. Only the PSI trigger fired, so the model was retrained, registered as version 2 and promoted.
- **API:** `/health` and `/predict` demonstrated (full record, partial record, invalid requests rejected with 422); 3/3 pytest smoke tests pass; 23 predictions logged.


## Streamlit front end (optional UI)

`streamlit_app.py` is a user-friendly front end for the API. It never loads the model itself: it sends the form to `POST /predict`, so serving, validation and prediction logging stay in the FastAPI service.

```bash
pip install -r requirements-ui.txt
uvicorn app:app --port 8000            # terminal 1: the API
streamlit run streamlit_app.py         # terminal 2: the UI, opens http://localhost:8501
```

Features: grouped patient form, one-click high-risk and low-risk examples, a risk card (low / moderate / high) with the follow-up decision at the 0.50 threshold, data-driven notes on the main risk factors, live API status and the production model's test metrics. Set `API_URL` to point the UI at another API address (for example the Docker container).

## Docker and GitHub Actions evidence (run on your machine)

Docker:

```bash
docker build -t readmission-api .
docker run -d -p 8000:8000 --name readmission readmission-api
docker ps
curl http://localhost:8000/health
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" \
  -d '{"features": {"age": 75, "time_in_hospital": 6, "number_inpatient": 2, "discharge_disposition_id": 3, "diag_1_group": "Circulatory"}}'
docker stop readmission && docker rm readmission
```

GitHub Actions:

```bash
git init && git add . && git commit -m "Hospital readmission MLOps capstone"
git branch -M main
git remote add origin https://github.com/<your-username>/hospital-readmission-mlops.git
git push -u origin main
```

Then open the repository's **Actions** tab, wait for the `ci` workflow to turn green, and screenshot the run with the "Run tests" step expanded.

## Submission files

The PDF report, three executed notebooks, and required source modules are in this project. Local model artifacts and MLflow data are retained under `artifacts/`, `mlruns/` and `mlflow.db` to support the API/registry demonstration (CI needs `artifacts/` committed, because the tests load the trained pipeline).

## Google Colab

All three `.ipynb` files are Colab notebooks. The project needs its `src/`, `config.py`, and `data/` files beside the notebooks, so extract the complete ZIP into Google Drive and run the notebook from that project folder.

```python
from google.colab import drive
drive.mount('/content/drive')
%cd "/content/drive/MyDrive/MLOps 1 - Starter"
!pip install -r requirements.txt
```

Run the notebooks from top to bottom in this order: data preparation, model development and tracking, operations and monitoring. The CSV is included in `data/`. Colab provides the Linux OpenMP runtime for XGBoost.

## Visual Studio Code

Open the extracted `MLOps 1 - Starter` folder in VS Code. Select a Python 3.11 interpreter, install the Python and Jupyter extensions, and create the environment:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install jupyter ipykernel
```

On macOS, install XGBoost's runtime first with `brew install libomp`. Select `.venv` as the notebook kernel, then run the notebooks in the order above. The `.py` files under `src/` and `app.py` are ready for editing in VS Code.
