"""Feature and prediction drift monitoring against the saved training reference."""
import json
import numpy as np
import pandas as pd
import joblib
import config as cfg


def population_stability_index(reference, current, bins=10):
    ref = np.asarray(reference, dtype=float); cur = np.asarray(current, dtype=float)
    ref = ref[np.isfinite(ref)]; cur = cur[np.isfinite(cur)]
    if not len(ref) or not len(cur):
        return 0.0
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        lo, hi = float(ref.min()), float(ref.max())
        if lo == hi:
            lo, hi = lo - 0.5, hi + 0.5
        edges = np.linspace(lo, hi, 3)
    edges[0], edges[-1] = -np.inf, np.inf
    rh, _ = np.histogram(ref, bins=edges); ch, _ = np.histogram(cur, bins=edges)
    rp = np.maximum(rh / len(ref), 1e-6); cp = np.maximum(ch / len(cur), 1e-6)
    return float(np.sum((cp - rp) * np.log(cp / rp)))


def _walk(obj):
    if isinstance(obj, dict):
        yield obj
        for val in obj.values():
            yield from _walk(val)
    elif isinstance(obj, list):
        for val in obj:
            yield from _walk(val)


def _evidently_drift(reference, current):
    """Run Evidently when available and normalize its varying report schema."""
    from evidently import Report
    from evidently.presets import DataDriftPreset
    report = Report([DataDriftPreset()])
    result = report.run(reference_data=reference, current_data=current)
    report_path = cfg.ARTIFACT_DIR / "drift_report.html"
    result.save_html(str(report_path))
    summary = result.dict() if hasattr(result, "dict") else json.loads(result.json())
    drifted, total, dataset_drift = 0, 0, False
    # Evidently 0.7 emits DriftedColumnsCount as {count, share}; the preset's
    # dataset-level drift threshold is 0.50 of columns, distinct from our 0.30 trigger.
    for item in summary.get("metrics", []):
        if "DriftedColumnsCount" in item.get("metric_name", ""):
            value = item.get("value", {})
            drifted = int(value.get("count", 0))
            share = float(value.get("share", 0.0))
            total = int(round(drifted / share)) if share > 0 else len(reference.columns)
            dataset_drift = share > 0.5
            break
    return drifted, total, dataset_drift


def run_monitoring():
    cfg.ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    reference = pd.read_csv(cfg.ARTIFACT_DIR / "reference_sample.csv")
    current = pd.read_csv(cfg.ARTIFACT_DIR / "current_batch.csv")
    model = joblib.load(cfg.ARTIFACT_DIR / "best_model.pkl")
    cols = json.loads((cfg.ARTIFACT_DIR / "input_columns.json").read_text())
    missing = [c for c in cols if c not in current]
    for col in missing:
        current[col] = np.nan
    ref_score = model.predict_proba(reference[cols])[:, 1]
    cur_score = model.predict_proba(current[cols])[:, 1]
    psi = population_stability_index(ref_score, cur_score)
    drifted, total, dataset_drift = _evidently_drift(reference[cols], current[cols])
    out = {"prediction_psi": psi, "number_of_drifted_columns": drifted,
           "number_of_columns": total, "share_drifted": drifted / total if total else 0.0,
           "dataset_drift": dataset_drift, "reference_rows": len(reference),
           "current_rows": len(current), "interpretation":
           "Prediction PSI > 0.20 indicates meaningful score-distribution shift; review outcomes before acting."}
    (cfg.ARTIFACT_DIR / "drift_summary.json").write_text(json.dumps(out, indent=2))
    return out

if __name__ == "__main__":
    print(run_monitoring())
