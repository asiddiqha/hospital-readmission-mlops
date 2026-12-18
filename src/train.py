"""Train, evaluate, track, register, and persist the selected readmission model."""
import json
from pathlib import Path
import joblib
import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
import config as cfg
from src import data_prep as dp
from src.evaluate import compute_metrics


def _jsonable(value):
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if hasattr(value, "item"):
        return value.item()
    return str(value)


def train_and_log():
    X_train, X_val, X_test, y_train, y_val, y_test = dp.get_splits()
    numeric, categorical = dp.get_feature_lists(X_train)
    pos = int(y_train.sum()); neg = len(y_train) - pos
    scale = neg / max(pos, 1)
    models = {
        "logistic_regression": Pipeline([("preprocessor", dp.build_preprocessor(numeric, categorical)),
            ("classifier", LogisticRegression(class_weight="balanced", max_iter=1000,
                                                random_state=cfg.RANDOM_STATE, solver="liblinear"))]),
        "xgboost": Pipeline([("preprocessor", dp.build_preprocessor(numeric, categorical)),
            ("classifier", XGBClassifier(scale_pos_weight=scale, **cfg.XGB_PARAMS))]),
    }
    mlflow.set_tracking_uri(cfg.MLFLOW_TRACKING_URI)
    mlflow.set_experiment(cfg.MLFLOW_EXPERIMENT)
    results, run_uris = {}, {}
    for name, model in models.items():
        with mlflow.start_run(run_name=name) as run:
            model.fit(X_train, y_train)
            metrics = compute_metrics(y_val, model.predict_proba(X_val)[:, 1])
            params = {"model": name, "random_state": cfg.RANDOM_STATE,
                      "scale_pos_weight": round(scale, 4) if name == "xgboost" else 1.0,
                      "numeric_features": len(numeric), "categorical_features": len(categorical),
                      "train_rows": len(X_train)}
            if name == "xgboost":
                params.update({k: v for k, v in cfg.XGB_PARAMS.items() if k not in ("n_jobs",)})
            else:
                params.update({"class_weight": "balanced", "solver": "liblinear", "max_iter": 1000})
            mlflow.log_params(params)
            mlflow.log_metrics({"val_" + k: v for k, v in metrics.items()})
            # Log the full pipeline with an input example, so MLflow stores the input signature.
            info = mlflow.sklearn.log_model(model, name="model", input_example=X_train.head(3))
            results[name] = {"model": model, "validation_metrics": metrics}
            run_uris[name] = {"run_id": run.info.run_id, "model_uri": info.model_uri}
    best_name = max(results, key=lambda n: results[n]["validation_metrics"]["roc_auc"])
    best = results[best_name]["model"]
    test_metrics = compute_metrics(y_test, best.predict_proba(X_test)[:, 1])
    best_run = run_uris[best_name]["run_id"]
    model_uri = run_uris[best_name]["model_uri"]
    model_version = mlflow.register_model(model_uri, cfg.REGISTERED_MODEL)
    client = MlflowClient()
    val = results[best_name]["validation_metrics"]
    # Promotion gate: move the production alias only if the new version is at least as good
    # (validation ROC-AUC) as the version currently in production. First registration always promotes.
    promoted, previous = True, None
    try:
        current = client.get_model_version_by_alias(cfg.REGISTERED_MODEL, "production")
        previous = current.version
        current_auc = float(current.tags.get("val_roc_auc", "nan"))
        promoted = not (val["roc_auc"] < current_auc)
    except Exception:
        pass  # no production version yet
    if promoted:
        client.set_registered_model_alias(cfg.REGISTERED_MODEL, "production", model_version.version)
    # Governance metadata on the version: why it was chosen and how it performed.
    client.update_model_version(cfg.REGISTERED_MODEL, model_version.version,
        description="%s selected by validation ROC-AUC %.4f (test ROC-AUC %.4f, recall %.4f)."
                    % (best_name, val["roc_auc"], test_metrics["roc_auc"], test_metrics["recall"]))
    for key, value in {"model_type": best_name, "selection_metric": "val_roc_auc",
                       "val_roc_auc": val["roc_auc"], "test_roc_auc": test_metrics["roc_auc"],
                       "test_recall": test_metrics["recall"], "source_run_id": best_run,
                       "promoted_to_production": promoted, "previous_production_version": previous}.items():
        client.set_model_version_tag(cfg.REGISTERED_MODEL, model_version.version, key, str(value))
    cfg.ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    if promoted:  # the API serves whatever is in production
        joblib.dump(best, cfg.ARTIFACT_DIR / "best_model.pkl")
    (cfg.ARTIFACT_DIR / "input_columns.json").write_text(json.dumps(list(X_train.columns), indent=2))
    (cfg.ARTIFACT_DIR / "metrics.json").write_text(json.dumps({
        "selected_model": best_name, "selection_metric": "validation_roc_auc",
        "validation": results[best_name]["validation_metrics"], "test": test_metrics,
        "registry_model": cfg.REGISTERED_MODEL, "registered_version": str(model_version.version),
        "promoted_to_production": promoted,
        "production_alias_version": str(model_version.version if promoted else previous)
    }, indent=2))
    reference = X_train.sample(min(2000, len(X_train)), random_state=cfg.RANDOM_STATE)
    reference.to_csv(cfg.ARTIFACT_DIR / "reference_sample.csv", index=False)
    return best_name, test_metrics

if __name__ == "__main__":
    print(train_and_log())
