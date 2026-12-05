from __future__ import annotations
import datetime as dt
import json
import logging
import math
import threading
import time
from pathlib import Path
import numpy as np
import pandas as pd
from . import metrics as M
from .client import MarketClient, TransportError
from .config import Settings
from .contract import agent_event_payload, prediction_payload
from .data import canonical_sha256, df_to_bars, file_sha256, load_csv, merge_history, validate_bars
from .drift import data_drift, performance_drift
from .evidence import EvidenceLog
from .features import latest_feature_row
from .model import predict_probability
from .policy import Policy
from .registry import Registry, utcnow
from .store import Store
from .training import train_and_gate, write_manifest

log = logging.getLogger(__name__)
CENTRAL_ACTIONS = {"VALIDATE", "DRIFT_CHECK", "RETRAIN_REQUESTED", "TRAIN", "QUALITY_CHECK", "PROMOTE",
                   "REJECT", "ABSTAIN", "ERROR"}
FINAL_SUBMISSION_STATES = {"ACCEPTED", "REJECTED_401", "REJECTED_403", "REJECTED_409", "REJECTED_422",
                           "CLOSED_UNACCEPTED"}


def parse_utc(value: str | None) -> float | None:
    if not value:
        return None
    return dt.datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()


def clean(obj):
    """Make details JSON-safe (no NaN/inf, no numpy types)."""
    if isinstance(obj, dict):
        return {str(k): clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        return float(obj) if math.isfinite(float(obj)) else None
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def bounded(details: dict, limit: int = 60_000) -> dict:
    text = json.dumps(details, default=str)
    if len(text) <= limit:
        return details
    return {"truncated": True, "keys": sorted(details)[:50], "size": len(text)}


class Agent:
    def __init__(self, settings: Settings, policy: Policy, client: MarketClient | None = None,
                 sleep=time.sleep):
        self.s = settings
        self.policy = policy
        self.sleep = sleep
        self.session_id = settings.session_id if settings.is_replay else "offline"
        self.evidence = EvidenceLog(settings.evidence_path)
        self.store = Store(settings.evidence_path / "state.db")
        self.registry = Registry(settings.evidence_path / "models")
        self.client = client
        if settings.is_replay and self.client is None:
            self.client = MarketClient(settings.market_api_url, settings.market_api_token, settings.http_timeout)
        self._model_lock = threading.RLock()
        self._retrain_lock = threading.Lock()
        self._retrain_thread: threading.Thread | None = None
        self._outbox_thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._trace_lock = threading.Lock()
        self.state = "STARTING"
        self.last_action = None
        self.last_event_id = self.store.get("last_event_id")
        self.last_receipt_id = self.store.get("last_receipt_id")
        self.drift_detected = bool(self.store.get("drift_active", False))
        self.artifact, self.model_meta = None, None
        self.reload_model()
        M.set_thresholds(policy)
        M.DRIFT_DETECTED.set(1 if self.drift_detected else 0)


    def reload_model(self) -> None:
        artifact, meta = self.registry.load_serving()
        with self._model_lock:
            self.artifact, self.model_meta = artifact, meta
        M.set_model(meta)

    def model_ready(self) -> bool:
        return self.artifact is not None


    def status(self) -> dict:
        return {"roll_no": self.s.roll_no, "last_event_id": self.last_event_id, "state": self.state,
                "last_action": self.last_action,
                "model_version": self.model_meta.get("version") if self.model_meta else None,
                "drift_detected": self.drift_detected, "last_receipt_id": self.last_receipt_id,
                "mode": self.s.data_mode, "session_id": self.session_id,
                "retrain_running": bool(self._retrain_thread and self._retrain_thread.is_alive()),
                "pending_retrain": self.store.get("pending_retrain")}

    def latest_prediction(self) -> dict | None:
        return self.store.get("latest_prediction")

    # ================================================================== tracing
    def trace(self, action: str, outcome: str, details: dict, event_id: str | None = None,
              central: bool | None = None) -> str:
        with self._trace_lock:
            seq = int(self.store.get("evidence_seq", 0)) + 1
            self.store.set("evidence_seq", seq)
        evidence_id = f"{event_id or 'session'}-{action.lower()}-{seq}"[:128]
        details = bounded(clean(details))
        version = self.model_meta.get("version") if self.model_meta else None
        ts = utcnow()
        self.evidence.append("agent_events.jsonl", {
            "timestamp_utc": ts, "roll_no": self.s.roll_no, "session_id": self.session_id,
            "event_id": event_id, "action": action, "outcome": outcome, "model_version": version,
            "details": details, "evidence_id": evidence_id})
        self.last_action = action
        send = (action in CENTRAL_ACTIONS) if central is None else central
        if self.s.is_replay and send:
            payload = agent_event_payload(roll_no=self.s.roll_no, session_id=self.session_id, event_id=event_id,
                                          evidence_id=evidence_id, timestamp_utc=ts, action=action,
                                          outcome=outcome, model_version=version, details=details)
            self.store.enqueue_evidence(evidence_id, self.session_id, payload)
        return evidence_id


    def ensure_model(self, history: pd.DataFrame | None = None) -> None:
        if self.model_ready():
            return
        if history is None or history.empty:
            if not self.s.dataset_path.exists():
                self.trace("ERROR", "NO_TRAINING_DATA", {"dataset_path": str(self.s.dataset_path)})
                return
            history = validate_bars(df_to_bars(load_csv(self.s.dataset_path))).valid
            version = f"csv-md5:{self._md5(self.s.dataset_path)}"
        else:
            version = f"replay-history:{canonical_sha256(df_to_bars(history))[:16]}"
        self.retrain({"trigger": "bootstrap", "evidence_id": None, "event_id": None}, history, version)

    @staticmethod
    def _md5(path: Path) -> str:
        import hashlib
        h = hashlib.md5()
        h.update(Path(path).read_bytes())
        return h.hexdigest()


    def request_retrain(self, trigger: dict) -> None:
        """Start a background retrain (polling continues). If one is running, queue it."""
        with self._retrain_lock:
            if self._retrain_thread and self._retrain_thread.is_alive():
                self.store.set("pending_retrain", trigger)
                self.trace("RETRAIN_REQUESTED", "QUEUED_BEHIND_RUNNING_RETRAIN", trigger, trigger.get("event_id"))
                return
            history = self.store.history() if self.s.is_replay else self._offline_history()
            data_version = (f"replay-visible:{canonical_sha256(df_to_bars(history))[:16]}" if self.s.is_replay
                            else f"csv-md5:{self._md5(self.s.dataset_path)}")
            self._retrain_thread = threading.Thread(target=self.retrain, args=(trigger, history, data_version),
                                                    name="retrain", daemon=True)
            self._retrain_thread.start()

    def _offline_history(self) -> pd.DataFrame:
        return validate_bars(df_to_bars(load_csv(self.s.dataset_path))).valid

    def retrain(self, trigger: dict, history: pd.DataFrame, data_version: str,
                candidate_factory_override=None, ignore_incumbent: bool = False) -> dict:
        event_id = trigger.get("event_id")
        incumbent, inc_meta = self.artifact, self.model_meta
        if ignore_incumbent:
            incumbent = None
        result = train_and_gate(history, policy=self.policy, registry=self.registry,
                                trigger=trigger.get("trigger", "drift"), data_version=data_version,
                                tracking_uri=self.s.mlflow_tracking_uri, incumbent=incumbent,
                                incumbent_version=inc_meta.get("version") if inc_meta else None,
                                candidate_factory_override=candidate_factory_override)
        common = {"trigger": trigger.get("trigger"), "trigger_evidence_id": trigger.get("evidence_id"),
                  "data_version": data_version, "data_sha256": result.get("data_sha256"),
                  "label_cutoff": result.get("label_cutoff"), "n_labels": result.get("n_labels")}
        status = result["status"]
        if status == "BLOCKED":
            M.RETRAIN_BLOCKED.inc()
            self.store.set("pending_retrain", trigger)
            self.trace("TRAIN", "BLOCKED_INSUFFICIENT_DATA", {**common, "reason": result["reason"],
                                                               "min_train_labels": self.policy.min_train_labels},
                       event_id)
            return result
        if status == "FAILED":
            M.RETRAINS.labels(outcome="failed").inc()
            attempts = int((self.store.get("pending_retrain") or {}).get("attempts", 0)) + 1
            self.store.set("pending_retrain", {**trigger, "attempts": attempts} if attempts < 3 else None)
            self.trace("TRAIN", "FAILED", {**common, "reason": result.get("reason"), "attempt": attempts}, event_id)
            return result
        self.store.set("pending_retrain", None)
        self.trace("TRAIN", "COMPLETED", {**common, "candidate_id": result["candidate_id"],
                                          "candidate_sha256": result["model_sha256"],
                                          "selected_model": result["selected_model"],
                                          "cv_summary": result["cv_summary"],
                                          "mlflow_run_id": result["mlflow_run_id"],
                                          "mlflow_error": result.get("mlflow_error"),
                                          "artifact_ref": f"models/candidates/{result['candidate_id']}.joblib"},
                   event_id)
        gate = result["gate"]
        self.trace("QUALITY_CHECK", "PASS" if gate["passed"] else "FAIL",
                   {"candidate_id": result["candidate_id"], "incumbent_version": result.get("previous_version"),
                    "candidate_brier": gate["candidate_brier"], "baseline_brier": gate["baseline_brier"],
                    "incumbent_brier": gate["incumbent_brier"], "checks": gate["checks"],
                    "criteria": gate["criteria"], "holdout": gate.get("holdout")}, event_id)
        old_version = inc_meta.get("version") if inc_meta else None
        old_sha = inc_meta.get("model_sha256") if inc_meta else None
        if status == "PROMOTED":
            self.reload_model()
            serving = self.model_meta or {}
            M.RETRAINS.labels(outcome="promoted").inc()
            self.trace("PROMOTE", "DEPLOYED", {"old_version": old_version, "old_sha256": old_sha,
                                               "new_version": serving.get("version"),
                                               "new_sha256": serving.get("model_sha256"),
                                               "serving_verified": serving.get("version") == result["version"],
                                               "mlflow_run_id": result["mlflow_run_id"],
                                               "trained_through": serving.get("trained_through")}, event_id)
        else:
            M.RETRAINS.labels(outcome="rejected").inc()
            self.trace("REJECT", "INCUMBENT_KEPT", {"candidate_id": result["candidate_id"],
                                                    "candidate_sha256": result["model_sha256"],
                                                    "serving_version": old_version, "serving_sha256": old_sha,
                                                    "failed_checks": [k for k, v in gate["checks"].items() if not v]},
                       event_id)
        try:
            write_manifest(self.registry, self.s.evidence_path / "model_manifest.json")
        except Exception as exc:  
            log.error("manifest write failed: %s", exc)
        return result


    def check_drift(self, history: pd.DataFrame, event_id: str | None) -> dict:
        with self._model_lock:
            reference = self.artifact.get("reference") if self.artifact else None
        d = data_drift(reference, history, self.policy)
        perf = performance_drift(self.store.matured(), self.policy)
        detected = bool(d["detected"] or perf["detected"])
        for name in ("psi_returns", "psi_log_volume", "vol_ratio", "volume_level"):
            if d.get(name) is not None and math.isfinite(d[name]):
                M.DRIFT_STAT.labels(name=name).set(d[name])
        if d.get("threshold") is not None:
            M.DRIFT_STAT.labels(name="psi_threshold_effective").set(d["threshold"])
        M.DRIFT_DETECTED.set(1 if detected else 0)
        outcome = "DETECTED" if detected else ("INSUFFICIENT" if d["status"] in ("INSUFFICIENT", "NO_REFERENCE")
                                               else "OK")
        evidence_id = self.trace("DRIFT_CHECK", outcome, {
            "data_drift": d, "performance_drift": perf, "statistic": d.get("statistic"),
            "threshold": d.get("threshold"), "window": {"current": d.get("current_window"),
                                                         "reference": d.get("reference_window")}}, event_id)
        idx = int(self.store.get("event_index", 0))
        was_active = bool(self.store.get("drift_active", False))
        last_alert = self.store.get("last_alert_index")
        actionable = detected and (not was_active or last_alert is None
                                   or idx - int(last_alert) >= self.policy.retrain_cooldown_events)
        if actionable:
            self.store.set("last_alert_index", idx)
            trigger = {"trigger": "drift", "evidence_id": evidence_id, "event_id": event_id,
                       "reasons": d.get("reasons", []) + perf.get("reasons", [])}
            self.trace("RETRAIN_REQUESTED", "ACTIONABLE_ALERT", trigger, event_id)
            self.request_retrain(trigger)
        else:
            pending = self.store.get("pending_retrain")
            if pending and not (self._retrain_thread and self._retrain_thread.is_alive()):
                self.trace("RETRAIN_REQUESTED", "RESUME_PENDING", pending, event_id)
                self.request_retrain({**pending, "event_id": event_id})
        self.store.set("drift_active", detected)
        self.drift_detected = detected
        return {"detected": detected, "evidence_id": evidence_id, "data": d, "performance": perf}


    def settle_labels(self, history: pd.DataFrame) -> None:
        closes = dict(zip(history["date"], history["close"]))
        for row in self.store.unsettled():
            a, t = row["as_of"], row["target_date"]
            if a in closes and t in closes:
                self.store.settle(row["session_id"], row["event_id"], int(closes[t] > closes[a]))
        perf = performance_drift(self.store.matured(), self.policy)
        matured = [m for m in self.store.matured() if m["probability_up"] is not None]
        M.ROLLING.labels(name="n_matured").set(len(matured))
        if perf.get("model_brier") is not None:
            M.ROLLING.labels(name="model_brier").set(perf["model_brier"])
            M.ROLLING.labels(name="baseline_brier").set(perf["baseline_brier"])
            M.ROLLING.labels(name="accuracy").set(perf["accuracy"])

    def baseline_prob(self, history: pd.DataFrame) -> float:
        c = history["close"].to_numpy(dtype=float)
        if len(c) < 2:
            return 0.5
        labels = (c[1:] > c[:-1]).astype(float)[-self.policy.baseline_window:]
        return float(np.clip(labels.mean(), self.policy.baseline_clip_low, self.policy.baseline_clip_high))

 
    def decide(self, history: pd.DataFrame, as_of: str, as_of_valid: bool) -> tuple[float | None, str, dict]:
        if not as_of_valid:
            return None, "INVALID_DATA", {"reason": f"as_of bar {as_of} missing or invalid in snapshot"}
        with self._model_lock:
            artifact, meta = self.artifact, self.model_meta
        if artifact is None:
            return None, "MODEL_UNAVAILABLE", {"reason": "no verified serving model"}
        if meta and meta.get("trained_through") and str(meta["trained_through"]) > as_of:
            self.request_retrain({"trigger": "causal-reset", "evidence_id": None, "event_id": None})
            return None, "MODEL_UNAVAILABLE", {"reason": "serving model trained past as_of (leakage guard)",
                                               "trained_through": meta["trained_through"]}
        if len(history) < self.policy.min_history_bars or history["date"].iloc[-1] != as_of:
            return None, "INSUFFICIENT_DATA", {"reason": "not enough consecutive valid history",
                                               "n_valid": int(len(history))}
        X = latest_feature_row(history)
        if X is None:
            return None, "INSUFFICIENT_DATA", {"reason": "features incomplete"}
        try:
            p = predict_probability(artifact, X)
        except Exception as exc:
            return None, "MODEL_UNAVAILABLE", {"reason": f"prediction failed: {exc}"}
        return p, "OK", {"features": X.iloc[0].to_dict(), "model_version": meta.get("version")}


    def run_offline(self) -> None:
        self.state = "OFFLINE"
        last_hash = None
        while not self._stop.is_set():
            try:
                if self.s.dataset_path.exists():
                    current = file_sha256(self.s.dataset_path)
                    if current != last_hash:
                        self.offline_cycle()
                        last_hash = current
                else:
                    self.state = "OFFLINE_NO_DATASET"
            except Exception as exc:
                log.exception("offline cycle failed")
                self.trace("ERROR", "OFFLINE_CYCLE_FAILED", {"error": str(exc)})
            self._stop.wait(max(self.s.poll_seconds, 5))

    def offline_cycle(self) -> dict:
        """Local-only decision on the latest CSV row. Never contacts the instructor API."""
        t0 = time.perf_counter()
        bars = df_to_bars(load_csv(self.s.dataset_path))
        data_sha = canonical_sha256(bars)
        as_of = max(b["date"] for b in bars if isinstance(b.get("date"), str))
        event_id = f"offline-{as_of}"
        self.trace("FETCH", "OK", {"source": str(self.s.dataset_path), "n_bars": len(bars), "data_sha256": data_sha},
                   event_id)
        report = validate_bars(bars)
        M.VALIDATION_FAILURES.inc(report.n_invalid)
        self.trace("VALIDATE", "FAILED_ROWS" if report.n_invalid else "OK", report.summary(), event_id)
        history = report.valid
        self.ensure_model()
        self.check_drift(history, event_id)
        p, reason, info = self.decide(history, as_of, report.is_date_valid(as_of))
        payload = prediction_payload(roll_no=self.s.roll_no, session_id=self.session_id, event_id=event_id,
                                     as_of=as_of, target_date=None, probability_up=p, model_meta=self.model_meta,
                                     data_sha256=data_sha, drift_detected=self.drift_detected, reason_code=reason)
        self.trace("PREDICT" if p is not None else "ABSTAIN", payload["status"], {**info, "reason_code": reason},
                   event_id)
        self.store.set("latest_prediction", payload)
        self.evidence.append("predictions.jsonl", {
            "timestamp_utc": utcnow(), "roll_no": self.s.roll_no, "session_id": self.session_id,
            "event_id": event_id, "attempt_no": 0, "payload": payload, "http_status": None, "receipt": None,
            "error": "offline mode: not submitted to central API"})
        M.PREDICTIONS.labels(status=payload["status"]).inc()
        M.LATENCY.observe(time.perf_counter() - t0)
        self.last_event_id = event_id
        self.state = "OFFLINE_READY"
        return payload


    def run_replay(self) -> None:
        self.state = "LISTENING"
        self.trace("FETCH", "LISTENER_STARTED", {"settings": self.s.redacted()}, None, central=False)
        self._outbox_thread = threading.Thread(target=self.outbox_loop, name="evidence-outbox", daemon=True)
        self._outbox_thread.start()
        backoff = self.s.poll_seconds
        while not self._stop.is_set():
            poll = self.s.poll_seconds
            try:
                resp = self.client.session()
                if resp.status in (401, 403):
                    self.state = "AUTH_ERROR"
                    self.trace("ERROR", f"SESSION_HTTP_{resp.status}", {"body": resp.body}, None)
                    self.sleep(max(poll * 4, 20))
                    continue
                if resp.status in (429, 503) or resp.status >= 500 or resp.body is None:
                    self.sleep(resp.retry_after or min(backoff, 30))
                    backoff = min(backoff * 2, 30)
                    continue
                backoff = self.s.poll_seconds
                body = resp.body
                if body.get("session_id") != self.s.session_id:
                    self.state = "SESSION_MISMATCH"
                    self.trace("ERROR", "SESSION_ID_MISMATCH", {"expected": self.s.session_id,
                                                                "got": body.get("session_id")}, None)
                    self.sleep(max(poll * 4, 20))
                    continue
                poll = float(body.get("poll_seconds") or self.s.poll_seconds)
                if body.get("evidence_deadline_utc"):
                    self.store.set("evidence_deadline_utc", body["evidence_deadline_utc"])
                phase = body.get("phase")
                if phase == "WAITING":
                    self.handle_waiting(body)
                elif phase == "OPEN":
                    self.handle_open(body)
                elif phase == "CLOSED":
                    self.handle_closed(body)
                elif phase == "FINISHED":
                    if self.handle_finished(body):
                        break
            except TransportError as exc:
                self.state = "API_UNREACHABLE"
                log.warning("session poll failed: %s", exc)
            except Exception as exc:
                log.exception("agent loop error")
                self.trace("ERROR", "LOOP_EXCEPTION", {"error": f"{type(exc).__name__}: {exc}"}, self.last_event_id)
            self.sleep(poll)


    def handle_waiting(self, body: dict) -> None:
        self.state = "WAITING"
        if self.store.get(f"warmed:{self.session_id}"):
            self.ensure_model(self.store.history())
            return
        resp = self.client.bars(self.s.bars_limit)
        if resp.status != 200 or not isinstance(resp.body, dict):
            return
        bars = resp.body.get("bars") or []
        ref = self.evidence.archive_snapshot(self.session_id, None, resp.body)
        report = validate_bars(bars)
        M.VALIDATION_FAILURES.inc(report.n_invalid)
        hist = merge_history(self.store.history(), report.valid, [b.get("date") for b in bars if isinstance(b, dict)])
        self.store.replace_history(hist)
        self.trace("VALIDATE", "WARMUP_FAILED_ROWS" if report.n_invalid else "WARMUP_OK",
                   {**report.summary(), "snapshot_ref": ref, "history_rows": len(hist)}, None,
                   central=report.n_invalid > 0)
        self.store.set(f"warmed:{self.session_id}", True)
        self.ensure_model(hist)
        self.ensure_causal_model(hist)

    def ensure_causal_model(self, hist: pd.DataFrame) -> None:
        """If the serving model was trained on dates later than the visible history (e.g. a CSV
        that overlaps the replay), it is leakage-unsafe: retrain on the visible history only."""
        if hist.empty or not self.model_meta:
            return
        last_visible = str(hist["date"].iloc[-1])
        if str(self.model_meta.get("trained_through")) <= last_visible:
            return
        self.trace("RETRAIN_REQUESTED", "LEAKAGE_UNSAFE_MODEL",
                   {"trained_through": self.model_meta.get("trained_through"), "visible_through": last_visible},
                   None)
        version = f"replay-history:{canonical_sha256(df_to_bars(hist))[:16]}"
        self.retrain({"trigger": "causal-reset", "evidence_id": None, "event_id": None}, hist, version,
                     ignore_incumbent=True)

    def handle_open(self, body: dict) -> None:
        event_id = body["event_id"]
        sub = self.store.submission(self.session_id, event_id)
        if sub is None:
            self.process_event(body)
            return
        self.last_event_id = event_id
        if sub["status"] in FINAL_SUBMISSION_STATES:
            self.state = "WAITING_NEXT_EVENT"
            return
        self.submit(sub["payload"], parse_utc(body.get("deadline_utc")))

    def handle_closed(self, body: dict) -> None:
        self.state = "WAITING_NEXT_EVENT"
        event_id = body.get("event_id")
        if not event_id:
            return
        sub = self.store.submission(self.session_id, event_id)
        if sub and sub["status"] not in FINAL_SUBMISSION_STATES and not self.store.get(f"closed_retry:{event_id}"):
            self.store.set(f"closed_retry:{event_id}", True)
            self.submit(sub["payload"], time.time() + 10, recovery=True)

    def handle_finished(self, body: dict) -> bool:
        if not self.store.get(f"finished:{self.session_id}"):
            resp = self.client.bars(self.s.bars_limit)
            if resp.status == 200 and isinstance(resp.body, dict):
                bars = resp.body.get("bars") or []
                self.evidence.archive_snapshot(self.session_id, "final", resp.body)
                report = validate_bars(bars)
                hist = merge_history(self.store.history(), report.valid,
                                     [b.get("date") for b in bars if isinstance(b, dict)])
                self.store.replace_history(hist)
                self.settle_labels(hist)
            self.store.set(f"finished:{self.session_id}", True)
            self.trace("FETCH", "SESSION_FINISHED", {"as_of": body.get("as_of"),
                                                     "matured": len(self.store.matured())}, None, central=False)
        self.state = "FINISHED"
        deadline = parse_utc(self.store.get("evidence_deadline_utc"))
        if self.store.count_evidence("PENDING") == 0 or (deadline and time.time() > deadline):
            self.state = "FINISHED"
            return True
        return False


    def process_event(self, session: dict) -> None:
        t0 = time.perf_counter()
        event_id, as_of, target = session["event_id"], session.get("as_of"), session.get("next_session")
        deadline = parse_utc(session.get("deadline_utc"))
        self.state = "PROCESSING"
        self.last_event_id = event_id
        self.store.set("last_event_id", event_id)
        self.store.set("event_index", int(self.store.get("event_index", 0)) + 1)


        resp = None
        while deadline is None or time.time() < deadline - 3:
            try:
                resp = self.client.bars(self.s.bars_limit)
            except TransportError as exc:
                self.trace("FETCH", "TRANSPORT_ERROR", {"error": str(exc)}, event_id, central=False)
                self.sleep(1)
                continue
            if resp.status in (429, 503) or resp.status >= 500:
                self.sleep(resp.retry_after or 1)
                continue
            break
        if resp is None or resp.status != 200 or not isinstance(resp.body, dict):
            self.trace("ERROR", "BARS_UNAVAILABLE", {"http_status": getattr(resp, "status", None)}, event_id)
            self._decide_and_submit(event_id, as_of, target, None, None, False, deadline, t0,
                                    extra={"reason": "snapshot unavailable"})
            return
        body = resp.body
        mismatch = {k: (session.get(k), body.get(k)) for k in ("session_id", "event_id", "as_of")
                    if session.get(k) != body.get(k)}
        if mismatch:
            self.trace("FETCH", "EVENT_CHANGED_DISCARDED", {"mismatch": mismatch}, event_id, central=False)
            self.store.set("event_index", int(self.store.get("event_index", 1)) - 1)
            return  
        bars = body.get("bars") or []
        snapshot_ref = self.evidence.archive_snapshot(self.session_id, event_id, body)
        data_sha = canonical_sha256(bars)
        self.trace("FETCH", "OK", {"n_bars": len(bars), "as_of": as_of, "data_sha256": data_sha,
                                   "snapshot_ref": snapshot_ref}, event_id, central=False)

        report = validate_bars(bars)
        future = report.valid[report.valid["date"] > as_of] if not report.valid.empty else report.valid
        if len(future):
            report.invalid += [{"date": d, "reasons": ["date_after_as_of"]} for d in future["date"]]
            report.valid = report.valid[report.valid["date"] <= as_of].reset_index(drop=True)
            report.n_valid = len(report.valid)
        M.VALIDATION_FAILURES.inc(report.n_invalid)
        as_of_valid = report.is_date_valid(as_of)
        self.trace("VALIDATE", "FAILED_ROWS" if report.n_invalid else "OK",
                   {**report.summary(), "as_of": as_of, "as_of_valid": as_of_valid, "snapshot_ref": snapshot_ref},
                   event_id, central=bool(report.n_invalid))


        hist = merge_history(self.store.history(), report.valid, [b.get("date") for b in bars if isinstance(b, dict)])
        hist = hist[hist["date"] <= as_of].reset_index(drop=True)
        self.store.replace_history(hist)
        self.settle_labels(hist)
        self.check_drift(hist, event_id)
        self._decide_and_submit(event_id, as_of, target, hist, data_sha, as_of_valid, deadline, t0)

    def _decide_and_submit(self, event_id, as_of, target, hist, data_sha, as_of_valid, deadline, t0, extra=None):
        if hist is None:
            p, reason, info = None, "INVALID_DATA", extra or {}
        else:
            p, reason, info = self.decide(hist, as_of, as_of_valid)
        if p is None and reason != "INVALID_DATA" and data_sha is None:
            reason = "INVALID_DATA"
        meta = self.model_meta if (p is not None or reason != "MODEL_UNAVAILABLE") else None
        try:
            payload = prediction_payload(roll_no=self.s.roll_no, session_id=self.session_id, event_id=event_id,
                                         as_of=as_of, target_date=target, probability_up=p, model_meta=meta,
                                         data_sha256=data_sha, drift_detected=self.drift_detected,
                                         reason_code=reason)
        except ValueError as exc:
            p, reason, info = None, "MODEL_UNAVAILABLE", {"reason": f"payload guard: {exc}"}
            payload = prediction_payload(roll_no=self.s.roll_no, session_id=self.session_id, event_id=event_id,
                                         as_of=as_of, target_date=target, probability_up=None, model_meta=None,
                                         data_sha256=data_sha,
                                         drift_detected=self.drift_detected,
                                         reason_code=reason if data_sha else "INVALID_DATA")
        self.trace("PREDICT" if p is not None else "ABSTAIN", payload["status"],
                   {**info, "reason_code": payload["reason_code"], "probability_up": p}, event_id)
        if not self.store.create_submission(self.session_id, event_id, payload):
            payload = self.store.submission(self.session_id, event_id)["payload"]  
        base = self.baseline_prob(hist) if hist is not None and len(hist) > 1 else 0.5
        self.store.record_prediction(self.session_id, event_id, as_of, target, payload["status"],
                                     payload["probability_up"], base, payload["model_version"])
        self.store.set("latest_prediction", payload)
        if payload["probability_up"] is not None:
            M.LAST_PROB.set(payload["probability_up"])
        self.submit(payload, deadline)
        M.LATENCY.observe(time.perf_counter() - t0)
        M.EVENTS.inc()
        M.LAST_EVENT_TS.set(time.time())

    
    def submit(self, payload: dict, deadline: float | None, recovery: bool = False) -> bool:
        event_id = payload["event_id"]
        backoff = 0.5
        while True:
            sub = self.store.submission(self.session_id, event_id)
            attempt_no = (sub["attempts"] if sub else 0) + 1
            if not recovery and deadline is not None and time.time() > deadline - 0.5:
                self.store.update_submission(self.session_id, event_id, status="EXPIRED", error="deadline passed",
                                             increment=False)
                self.trace("SUBMIT", "DEADLINE_PASSED", {"attempts": attempt_no - 1}, event_id, central=False)
                return False
            http_status, receipt, error, retry_after = None, None, None, None
            try:
                resp = self.client.submit_prediction(payload)
                http_status, retry_after = resp.status, resp.retry_after
                if resp.status in (200, 201) and isinstance(resp.body, dict) and resp.body.get("status") == "ACCEPTED":
                    receipt = resp.body
                else:
                    error = json.dumps(resp.body)[:500] if resp.body is not None else f"HTTP {resp.status}"
            except TransportError as exc:
                error = str(exc)
            self.evidence.append("predictions.jsonl", {
                "timestamp_utc": utcnow(), "roll_no": self.s.roll_no, "session_id": self.session_id,
                "event_id": event_id, "attempt_no": attempt_no, "payload": payload, "http_status": http_status,
                "receipt": receipt, "error": error})
            if receipt:
                first = sub is None or sub["status"] != "ACCEPTED"
                self.store.update_submission(self.session_id, event_id, status="ACCEPTED", receipt=receipt,
                                             http_status=http_status)
                if first:
                    M.PREDICTIONS.labels(status=payload["status"]).inc()
                self.last_receipt_id = receipt.get("receipt_id")
                self.store.set("last_receipt_id", self.last_receipt_id)
                self.trace("SUBMIT", "ACCEPTED", {"http_status": http_status, "receipt": receipt,
                                                  "attempt_no": attempt_no}, event_id, central=False)
                self.state = "WAITING_NEXT_EVENT"
                return True
            M.SUBMISSION_FAILURES.inc()
            if http_status in (401, 403, 409, 422):
                final = "CLOSED_UNACCEPTED" if (recovery and http_status == 409) else f"REJECTED_{http_status}"
                self.store.update_submission(self.session_id, event_id, status=final, http_status=http_status,
                                             error=error)
                self.trace("ERROR", f"SUBMIT_HTTP_{http_status}", {"error": error, "attempt_no": attempt_no}, event_id)
                return False
            self.store.update_submission(self.session_id, event_id, status="PENDING", http_status=http_status,
                                         error=error)
            if recovery:
                return False
            self.sleep(retry_after if retry_after else backoff)
            backoff = min(backoff * 2, 5)

    
    def outbox_loop(self) -> None:
        while not self._stop.is_set():
            sent_any = self.flush_outbox()
            self._stop.wait(0.5 if sent_any else 2)

    def flush_outbox(self, max_items: int = 20) -> bool:
        deadline = parse_utc(self.store.get("evidence_deadline_utc"))
        sent = False
        for item in self.store.pending_evidence(max_items):
            if deadline and time.time() > deadline:
                self.store.update_evidence(item["evidence_id"], status="EXPIRED", error="evidence cutoff passed")
                continue
            http_status, receipt, error, retry_after = None, None, None, None
            try:
                resp = self.client.submit_agent_event(item["payload"])
                http_status, retry_after = resp.status, resp.retry_after
                if resp.status in (200, 201) and isinstance(resp.body, dict) and resp.body.get("status") == "ACCEPTED":
                    receipt = resp.body
                else:
                    error = json.dumps(resp.body)[:500] if resp.body is not None else f"HTTP {resp.status}"
            except TransportError as exc:
                error = str(exc)
            self.evidence.append("agent_receipts.jsonl", {"timestamp_utc": utcnow(), "payload": item["payload"],
                                                          "http_status": http_status, "receipt": receipt,
                                                          "error": error})
            if receipt:
                self.store.update_evidence(item["evidence_id"], status="ACCEPTED", receipt=receipt)
                M.EVIDENCE.labels(outcome="accepted").inc()
                sent = True
            elif http_status in (401, 403, 409, 413, 422):
                self.store.update_evidence(item["evidence_id"], status=f"REJECTED_{http_status}", error=error)
                M.EVIDENCE.labels(outcome="failed").inc()
            else:
                self.store.update_evidence(item["evidence_id"], status="PENDING", error=error)
                M.EVIDENCE.labels(outcome="failed").inc()
                self._stop.wait(retry_after or 2)
                break
        return sent

    def run(self) -> None:
        M.AGENT_UP.set(1)
        try:
            self.ensure_model()          
            if self.s.is_replay:
                self.run_replay()
            else:
                self.run_offline()
        finally:
            M.AGENT_UP.set(0)

    def stop(self) -> None:
        self._stop.set()
