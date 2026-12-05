from __future__ import annotations
import math

SCHEMA_VERSION = "1.0"
ABSTAIN_REASONS = {"INVALID_DATA", "INSUFFICIENT_DATA", "MODEL_UNAVAILABLE", "DRIFT_UNSAFE"}
AGENT_ACTIONS = {"FETCH", "VALIDATE", "DRIFT_CHECK", "RETRAIN_REQUESTED", "TRAIN", "QUALITY_CHECK",
                 "PROMOTE", "REJECT", "PREDICT", "SUBMIT", "ABSTAIN", "ERROR"}
PREDICTION_KEYS = ["schema_version", "roll_no", "session_id", "event_id", "symbol", "as_of", "target_date",
                   "status", "direction", "probability_up", "model_version", "model_sha256",
                   "trained_through", "data_sha256", "drift_detected", "reason_code"]


def direction_for(probability_up: float) -> str:
    return "UP" if probability_up > 0.5 else "DOWN"


def prediction_payload(*, roll_no: str, session_id: str, event_id: str, as_of: str, target_date: str | None,
                       probability_up: float | None, model_meta: dict | None, data_sha256: str | None,
                       drift_detected: bool, reason_code: str = "OK", symbol: str = "NVDA") -> dict:
    model_meta = model_meta or {}
    if probability_up is None:
        if reason_code not in ABSTAIN_REASONS:
            raise ValueError(f"abstention needs a reason in {sorted(ABSTAIN_REASONS)}")
        status, direction, prob = "ABSTAINED", None, None
    else:
        prob = float(probability_up)
        if not math.isfinite(prob) or not 0.0 <= prob <= 1.0:
            raise ValueError(f"probability_up must be finite in [0,1], got {prob}")
        prob = round(prob, 6)
        status, direction = "PREDICTED", direction_for(prob)
        reason_code = "OK"
    trained_through = model_meta.get("trained_through")
    if trained_through and as_of and trained_through > as_of:
        raise ValueError("trained_through must not exceed as_of (leakage guard)")
    return {
        "schema_version": SCHEMA_VERSION,
        "roll_no": str(roll_no),
        "session_id": session_id,
        "event_id": event_id,
        "symbol": symbol,
        "as_of": as_of,
        "target_date": target_date,
        "status": status,
        "direction": direction,
        "probability_up": prob,
        "model_version": model_meta.get("version"),
        "model_sha256": model_meta.get("model_sha256"),
        "trained_through": trained_through,
        "data_sha256": data_sha256,
        "drift_detected": bool(drift_detected),
        "reason_code": reason_code,
    }


def validate_prediction_payload(p: dict) -> list[str]:
    """Contract check used by tests and by the local mock server."""
    errors = []
    if set(p.keys()) != set(PREDICTION_KEYS):
        errors.append(f"keys mismatch: {sorted(set(p) ^ set(PREDICTION_KEYS))}")
    if p.get("schema_version") != SCHEMA_VERSION:
        errors.append("schema_version")
    if p.get("status") == "PREDICTED":
        prob = p.get("probability_up")
        if not isinstance(prob, (int, float)) or not math.isfinite(prob) or not 0 <= prob <= 1:
            errors.append("probability_up")
        elif p.get("direction") != direction_for(prob):
            errors.append("direction")
        if p.get("reason_code") != "OK":
            errors.append("reason_code")
    elif p.get("status") == "ABSTAINED":
        if p.get("direction") is not None or p.get("probability_up") is not None:
            errors.append("abstention must have null direction/probability")
        if p.get("reason_code") not in ABSTAIN_REASONS:
            errors.append("reason_code")
    else:
        errors.append("status")
    for key in ("model_sha256", "data_sha256"):
        value = p.get(key)
        if value is not None and (len(value) != 64 or value != value.lower()
                                  or any(c not in "0123456789abcdef" for c in value)):
            errors.append(key)
    if p.get("data_sha256") is None and p.get("reason_code") != "INVALID_DATA":
        errors.append("data_sha256 may be null only for INVALID_DATA")
    if not isinstance(p.get("drift_detected"), bool):
        errors.append("drift_detected")
    return errors


def agent_event_payload(*, roll_no: str, session_id: str, event_id: str | None, evidence_id: str,
                        timestamp_utc: str, action: str, outcome: str, model_version: str | None,
                        details: dict) -> dict:
    if action not in AGENT_ACTIONS:
        raise ValueError(f"unknown action {action}")
    if not evidence_id or len(evidence_id) > 128:
        raise ValueError("evidence_id must be 1..128 chars")
    return {"schema_version": SCHEMA_VERSION, "roll_no": str(roll_no), "session_id": session_id,
            "event_id": event_id, "evidence_id": evidence_id, "timestamp_utc": timestamp_utc,
            "action": action, "outcome": str(outcome) or "UNKNOWN", "model_version": model_version,
            "details": details}
