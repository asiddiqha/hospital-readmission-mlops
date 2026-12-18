"""FastAPI service for the registered readmission pipeline."""
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

ARTIFACTS = Path(__file__).resolve().parent / "artifacts"
THRESHOLD = 0.5
app = FastAPI(title="Hospital Readmission Predictor", version="1.0")
logger = logging.getLogger("readmission_api")
_model = None
_columns = None
_load_lock = Lock()

class PredictRequest(BaseModel):
    features: dict = Field(..., description="Model input features (column -> value); omitted fields are imputed")


def _load_artifacts():
    global _model, _columns
    if _model is None or _columns is None:
        with _load_lock:
            model_path = ARTIFACTS / "best_model.pkl"
            columns_path = ARTIFACTS / "input_columns.json"
            if not model_path.exists() or not columns_path.exists():
                return None, None
            _model = joblib.load(model_path)
            _columns = json.loads(columns_path.read_text())
    return _model, _columns

@app.get("/health")
def health():
    model, _ = _load_artifacts()
    return {"status": "ok" if model is not None else "model_unavailable", "model_loaded": model is not None}

@app.post("/predict")
def predict(request: PredictRequest):
    if not request.features:
        raise HTTPException(status_code=422, detail="features must be a non-empty object")
    model, columns = _load_artifacts()
    if model is None:
        raise HTTPException(status_code=503, detail="Model artifacts are not available; train first")
    # Missing fields become NaN and are imputed inside the fitted preprocessing pipeline.
    row = pd.DataFrame([{col: request.features.get(col) for col in columns}], columns=columns)
    try:
        probability = float(model.predict_proba(row)[0, 1])
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=422, detail="Invalid feature value: %s" % exc)
    label = int(probability >= THRESHOLD)
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    log_row = {"timestamp": datetime.now(timezone.utc).isoformat(),
               "readmission_probability": probability, "readmitted_30d": label,
               "threshold": THRESHOLD, "provided_features": sorted(request.features)}
    with (ARTIFACTS / "predictions.log").open("a") as stream:
        stream.write(json.dumps(log_row, allow_nan=False) + "\n")
    return {"readmission_probability": probability, "readmitted_30d": label, "threshold": THRESHOLD}
