from __future__ import annotations
import datetime as dt
import json
import logging
import math
import os
import tempfile
import uuid
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss
from . import __version__
from .data import canonical_sha256, df_to_bars
from .features import FEATURES, build_dataset, log_returns, log_volume
from .model import (candidate_factories, rolling_baseline, safe_proba, save_artifact, score,
                    select_model)
from .policy import Policy
from .registry import Registry, utcnow

log = logging.getLogger(__name__)
EXPERIMENT = "nvda-direction"


def _finite(x) -> bool:
    return isinstance(x, (int, float)) and math.isfinite(x)


def evaluate_gate(cand: dict, baseline_brier: float, incumbent: dict | None, policy: Policy) -> dict:
    """Frozen, measurable promotion criteria (see policy.py / DECISIONS.md)."""
    checks = {
        "probabilities_finite_in_0_1": bool(cand["all_probs_valid"]),
        "not_degenerate": bool(cand["prob_std"] >= policy.gate_min_prob_std
                               or cand.get("family") == "base_rate_60"),
        "brier_vs_baseline": bool(_finite(cand["brier"]) and
                                  cand["brier"] <= baseline_brier + policy.gate_max_brier_over_baseline),
    }
    if incumbent is not None and _finite(incumbent.get("brier")):
        checks["brier_vs_incumbent"] = bool(
            cand["brier"] <= incumbent["brier"] + policy.gate_max_brier_over_incumbent)
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "criteria": {
            "brier_vs_baseline": f"candidate_brier <= baseline_brier + {policy.gate_max_brier_over_baseline}",
            "brier_vs_incumbent": f"candidate_brier <= incumbent_brier + {policy.gate_max_brier_over_incumbent}",
            "not_degenerate": f"prob_std >= {policy.gate_min_prob_std} unless the family is base_rate_60",
            "probabilities_finite_in_0_1": "all holdout probabilities finite and in [0,1]",
        },
        "candidate_brier": cand["brier"],
        "baseline_brier": baseline_brier,
        "incumbent_brier": incumbent.get("brier") if incumbent else None,
    }


def _log_mlflow(tracking_uri: str, run_name: str, params: dict, metrics: dict, tags: dict,
                artifacts: dict[str, Path]) -> tuple[str | None, str | None]:
    """Log one training run. Returns (run_id, error). Never raises: an MLflow outage
    must not stop the agent; the error is recorded in the trace instead."""
    os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "1")
    os.environ.setdefault("MLFLOW_HTTP_REQUEST_TIMEOUT", "10")
    os.environ.setdefault("MLFLOW_HTTP_REQUEST_BACKOFF_FACTOR", "1")
    try:
        import mlflow
        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment(EXPERIMENT)
        with mlflow.start_run(run_name=run_name) as run:
            mlflow.log_params({k: str(v)[:500] for k, v in params.items()})
            mlflow.log_metrics({k: float(v) for k, v in metrics.items() if _finite(v)})
            mlflow.set_tags({k: str(v) for k, v in tags.items()})
            for _, path in artifacts.items():
                mlflow.log_artifact(str(path))
            return run.info.run_id, None
    except Exception as exc: 
        log.error("MLflow logging failed: %s", exc)
        return None, f"{type(exc).__name__}: {exc}"


def set_mlflow_tag(tracking_uri: str, run_id: str | None, key: str, value: str) -> None:
    if not run_id:
        return
    os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "1")
    os.environ.setdefault("MLFLOW_HTTP_REQUEST_TIMEOUT", "10")
    try:
        from mlflow.tracking import MlflowClient
        MlflowClient(tracking_uri=tracking_uri).set_tag(run_id, key, value)
    except Exception as exc:  
        log.error("MLflow tag update failed: %s", exc)


def train_and_gate(df_valid: pd.DataFrame, *, policy: Policy, registry: Registry, trigger: str,
                   data_version: str, tracking_uri: str, incumbent: dict | None,
                   incumbent_version: str | None = None, as_of: str | None = None,
                   candidate_factory_override=None) -> dict:
    """Train a candidate on all currently visible valid data, gate it, promote or reject.

    ``candidate_factory_override`` is only used by tests to inject a deliberately bad model.
    """
    started = utcnow()
    df = df_valid.sort_values("date").reset_index(drop=True)
    if as_of is not None:
        df = df[df["date"] <= as_of].reset_index(drop=True)
    X, y, dates = build_dataset(df)
    data_sha = canonical_sha256(df_to_bars(df))
    trained_through = str(df["date"].iloc[-1]) if len(df) else None
    base = {"trigger": trigger, "data_version": data_version, "data_sha256": data_sha,
            "label_cutoff": trained_through, "n_labels": int(len(y)), "started_at": started}

    if len(y) < policy.min_train_labels:
        result = {**base, "status": "BLOCKED",
                  "reason": f"only {len(y)} labelled rows < min_train_labels={policy.min_train_labels}"}
        registry.record("BLOCKED", result)
        return result

    try:
        h = policy.holdout_size
        X_dev, y_dev = X.iloc[:-h], y.iloc[:-h]
        X_hold, y_hold = X.iloc[-h:], y.iloc[-h:].to_numpy()
        factories = candidate_factories()
        if candidate_factory_override is not None:
            best, cv_reports = "override", {}
            factory = candidate_factory_override
        else:
            best, cv_reports = select_model(X_dev, y_dev, policy)
            factory = factories[best]

        dev_model = factory()
        dev_model.fit(X_dev, y_dev.to_numpy())
        p_hold = safe_proba(dev_model, X_hold)
        cand = score(y_hold, p_hold)
        cand["all_probs_valid"] = bool(np.all(np.isfinite(p_hold)) and np.all((p_hold >= 0) & (p_hold <= 1)))
        cand["train_up_rate"] = float(np.mean(y_dev))
        cand["family"] = best
        base_p = rolling_baseline(y.to_numpy(), len(y) - h, len(y), policy)
        baseline_brier = float(brier_score_loss(y_hold, base_p))

        inc_scores = None
        if incumbent is not None:
            try:
                p_inc = safe_proba(incumbent["estimator"], X_hold[incumbent["features"]])
                inc_scores = score(y_hold, p_inc)
                inc_scores["trained_through"] = incumbent.get("trained_through")
            except Exception as exc:
                inc_scores = {"brier": None, "error": str(exc)}
        gate = evaluate_gate(cand, baseline_brier, inc_scores, policy)
        gate["holdout"] = {"first_date": str(dates.iloc[-h]), "last_date": str(dates.iloc[-1]), "n": h}

        final = factory()
        final.fit(X, y.to_numpy())
        candidate_id = f"cand-{dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%S')}-{uuid.uuid4().hex[:6]}"
        artifact = {
            "estimator": final,
            "features": list(FEATURES),
            "family": best,
            "candidate_id": candidate_id,
            "trained_through": trained_through,
            "data_sha256": data_sha,
            "data_version": data_version,
            "n_labels": int(len(y)),
            "reference": {"returns": log_returns(df)[-policy.drift_reference_size:].tolist(),
                          "log_volume": log_volume(df)[-policy.drift_reference_size:].tolist(),
                          "first_date": str(df["date"].iloc[max(0, len(df) - policy.drift_reference_size)]),
                          "last_date": trained_through},
            "holdout_metrics": cand,
            "code_version": __version__,
            "created_at": utcnow(),
        }
        cand_path = registry.root / "candidates" / f"{candidate_id}.joblib"
        model_sha = save_artifact(artifact, cand_path)
        version_if_promoted = registry.next_version() if gate["passed"] else None

        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp / "gate.json").write_text(json.dumps(gate, indent=2, default=str))
            (tmp / "cv_report.json").write_text(json.dumps(cv_reports, indent=2, default=str))
            params = {"selected_model": best, "trigger": trigger, "data_version": data_version,
                      "data_sha256": data_sha, "trained_through": trained_through,
                      "n_labels": len(y), "holdout_size": h, "features": ",".join(FEATURES),
                      "candidate_id": candidate_id, "incumbent_version": incumbent_version}
            metrics = {f"holdout_{k}": v for k, v in cand.items() if _finite(v)}
            metrics["holdout_baseline_brier"] = baseline_brier
            if inc_scores and _finite(inc_scores.get("brier")):
                metrics["holdout_incumbent_brier"] = inc_scores["brier"]
            for name, rep in cv_reports.items():
                metrics[f"cv_brier__{name}"] = rep.get("brier")
                metrics[f"cv_baseline_brier__{name}"] = rep.get("baseline_brier")
            metrics["gate_passed"] = 1.0 if gate["passed"] else 0.0
            tags = {"gate": "PASS" if gate["passed"] else "FAIL", "model_sha256": model_sha,
                    "git_sha": os.getenv("GIT_SHA", "unknown"),
                    "candidate_version": version_if_promoted or "rejected"}
            run_id, mlflow_error = _log_mlflow(tracking_uri, f"{trigger}-{candidate_id}", params,
                                               metrics, tags,
                                               {"model": cand_path, "gate": tmp / "gate.json",
                                                "cv": tmp / "cv_report.json"})

        meta = {"candidate_id": candidate_id, "model_sha256": model_sha, "family": best,
                "trained_through": trained_through, "data_sha256": data_sha,
                "data_version": data_version, "mlflow_run_id": run_id, "trigger": trigger,
                "holdout_metrics": cand, "gate": gate, "n_labels": int(len(y))}
        result = {**base, "candidate_id": candidate_id, "candidate_path": str(cand_path),
                  "model_sha256": model_sha, "selected_model": best, "gate": gate,
                  "mlflow_run_id": run_id, "mlflow_error": mlflow_error,
                  "cv_summary": {k: {"brier": v.get("brier"), "baseline_brier": v.get("baseline_brier")}
                                 for k, v in cv_reports.items()},
                  "previous_version": incumbent_version}
        if gate["passed"]:
            version = registry.promote(cand_path, meta, version=version_if_promoted)
            set_mlflow_tag(tracking_uri, run_id, "promoted_version", version)
            result.update(status="PROMOTED", version=version)
        else:
            registry.record("REJECT", {"candidate_id": candidate_id, "model_sha256": model_sha,
                                       "mlflow_run_id": run_id, "gate": gate,
                                       "serving_version": incumbent_version, "trigger": trigger})
            result.update(status="REJECTED", version=None)
        return result
    except Exception as exc:
        log.exception("Training failed")
        result = {**base, "status": "FAILED", "reason": f"{type(exc).__name__}: {exc}"}
        registry.record("FAILED", result)
        return result


def write_manifest(registry: Registry, out_path: str | Path) -> dict:
    """Model manifest required by submission.json."""
    data = registry.load()
    version = data.get("serving")
    meta = data["models"].get(version, {}) if version else {}
    manifest = {
        "serving_version": version,
        "model_path": f"models/{meta.get('path')}" if meta else None,
        "model_sha256": meta.get("model_sha256"),
        "family": meta.get("family"),
        "trained_through": meta.get("trained_through"),
        "data_sha256": meta.get("data_sha256"),
        "data_version": meta.get("data_version"),
        "mlflow_run_id": meta.get("mlflow_run_id"),
        "validation_metrics": meta.get("holdout_metrics"),
        "gate": meta.get("gate"),
        "all_versions": {v: {"model_sha256": m["model_sha256"], "mlflow_run_id": m.get("mlflow_run_id"),
                             "data_version": m.get("data_version"), "trained_through": m.get("trained_through"),
                             "promoted_at": m.get("promoted_at")} for v, m in data["models"].items()},
        "history": data["history"],
        "generated_at": utcnow(),
    }
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(manifest, indent=2, default=str))
    return manifest
