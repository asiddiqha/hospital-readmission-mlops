"""Multi-signal retraining decision and auditable workflow."""
import json
from datetime import datetime, timezone
import config as cfg
from src.train import train_and_log

PSI_THRESHOLD = 0.20
DRIFT_SHARE_THRESHOLD = 0.30


def decide(summary):
    reasons = []
    psi = float(summary.get("prediction_psi", 0.0))
    share = float(summary.get("share_drifted", 0.0))
    if psi > PSI_THRESHOLD:
        reasons.append("prediction PSI %.4f exceeds %.2f" % (psi, PSI_THRESHOLD))
    if share > DRIFT_SHARE_THRESHOLD:
        reasons.append("drifted feature share %.4f exceeds %.2f" % (share, DRIFT_SHARE_THRESHOLD))
    if bool(summary.get("dataset_drift", False)):
        reasons.append("Evidently flagged dataset-level drift")
    return reasons


def run_retraining_workflow():
    summary_path = cfg.ARTIFACT_DIR / "drift_summary.json"
    if not summary_path.exists():
        raise FileNotFoundError("Run monitoring before retraining")
    summary = json.loads(summary_path.read_text())
    reasons = decide(summary)
    decision = {"timestamp": datetime.now(timezone.utc).isoformat(), "triggered": bool(reasons),
                "reasons": reasons, "drift_summary": summary}
    if reasons:
        name, metrics = train_and_log()
        promo = json.loads((cfg.ARTIFACT_DIR / "metrics.json").read_text())
        decision.update({"action": "retrained_and_registered", "selected_model": name,
                         "test_metrics": metrics, "new_version": promo["registered_version"],
                         "promoted_to_production": promo["promoted_to_production"],
                         "production_version": promo["production_alias_version"]})
    else:
        decision["action"] = "no_retraining"
    cfg.ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    out = cfg.ARTIFACT_DIR / "retraining_decision.json"
    out.write_text(json.dumps(decision, indent=2))
    return decision

if __name__ == "__main__":
    print(json.dumps(run_retraining_workflow(), indent=2))
