from __future__ import annotations
from prometheus_client import Counter, Gauge, Histogram, Info

PREDICTIONS = Counter("nvda_predictions_total", "Accepted prediction records by status", ["status"])
VALIDATION_FAILURES = Counter("nvda_data_validation_failures_total", "Invalid bars rejected by validation")
DRIFT_DETECTED = Gauge("nvda_drift_detected", "1 if the latest drift check detected drift/bias")
RETRAINS = Counter("nvda_model_retrains_total", "Retraining attempts by outcome", ["outcome"])
LATENCY = Histogram("nvda_prediction_latency_seconds", "Event processing duration excluding polling",
                    buckets=(0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 20, 30, 60, 90))
SUBMISSION_FAILURES = Counter("nvda_submission_failures_total", "Failed prediction submission attempts")


RETRAIN_BLOCKED = Counter("nvda_model_retrain_blocked_total", "Retrains blocked by insufficient labelled data")
DRIFT_STAT = Gauge("nvda_drift_statistic", "Latest drift statistics", ["name"])
DRIFT_THRESHOLD = Gauge("nvda_drift_threshold", "Frozen drift thresholds", ["name"])
ROLLING = Gauge("nvda_rolling_performance", "Rolling matured-label performance", ["name"])
MODEL_VERSION = Gauge("nvda_model_version_number", "Numeric part of serving model version (0 = none)")
MODEL_INFO = Info("nvda_model", "Serving model identity")
LAST_PROB = Gauge("nvda_last_probability_up", "Last submitted probability_up")
EVENTS = Counter("nvda_events_processed_total", "OPEN events processed")
EVIDENCE = Counter("nvda_agent_evidence_total", "Central evidence deliveries", ["outcome"])
AGENT_UP = Gauge("nvda_agent_running", "1 while the agent loop is running")
LAST_EVENT_TS = Gauge("nvda_last_event_processed_timestamp_seconds", "Unix time of last processed event")

for status in ("PREDICTED", "ABSTAINED"):
    PREDICTIONS.labels(status=status)
for outcome in ("promoted", "rejected", "failed"):
    RETRAINS.labels(outcome=outcome)
for outcome in ("accepted", "failed"):
    EVIDENCE.labels(outcome=outcome)
for name in ("psi_returns", "psi_log_volume", "vol_ratio", "volume_level", "psi_threshold_effective"):
    DRIFT_STAT.labels(name=name)
for name in ("model_brier", "baseline_brier", "accuracy", "n_matured"):
    ROLLING.labels(name=name)
DRIFT_DETECTED.set(0)
MODEL_VERSION.set(0)


def set_thresholds(policy) -> None:
    DRIFT_THRESHOLD.labels(name="psi").set(policy.psi_threshold)
    DRIFT_THRESHOLD.labels(name="vol_ratio_high").set(policy.vol_ratio_high)
    DRIFT_THRESHOLD.labels(name="vol_ratio_low").set(policy.vol_ratio_low)
    DRIFT_THRESHOLD.labels(name="volume_level").set(policy.volume_level_threshold)


def set_model(meta: dict | None) -> None:
    if not meta:
        MODEL_VERSION.set(0)
        MODEL_INFO.info({"version": "none", "sha256": "", "trained_through": ""})
        return
    MODEL_VERSION.set(int(str(meta["version"]).rsplit("v", 1)[-1]))
    MODEL_INFO.info({"version": str(meta["version"]), "sha256": str(meta.get("model_sha256", "")),
                     "trained_through": str(meta.get("trained_through", ""))})
