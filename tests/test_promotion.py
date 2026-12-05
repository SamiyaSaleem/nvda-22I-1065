import numpy as np
from conftest import make_ohlcv
from nvda.agent import Agent
from nvda.registry import Registry
from nvda.training import train_and_gate


class InvertedModel:
    """Deliberately terrible candidate: confident and wrong."""
    classes_ = [0, 1]

    def fit(self, X, y):
        return self

    def predict_proba(self, X):
        p = np.where(X["ret_1"].to_numpy() > 0, 0.02, 0.98)
        return np.column_stack([1 - p, p])


def bootstrap(tmp_path, policy, df=None):
    reg = Registry(tmp_path / "models")
    df = make_ohlcv(n=700) if df is None else df
    res = train_and_gate(df, policy=policy, registry=reg, trigger="bootstrap", data_version="v1",
                         tracking_uri=f"file:{tmp_path / 'mlruns'}", incumbent=None)
    return reg, res, df


def test_passing_candidate_becomes_serving_model(tmp_path, policy):
    reg, first, df = bootstrap(tmp_path, policy)
    assert first["status"] == "PROMOTED" and reg.serving_version() == "nvda-v1"
    incumbent, meta = reg.load_serving()
    second = train_and_gate(df, policy=policy, registry=reg, trigger="drift", data_version="v2",
                            tracking_uri=f"file:{tmp_path / 'mlruns'}", incumbent=incumbent,
                            incumbent_version=meta["version"])
    assert second["status"] == "PROMOTED", second["gate"]
    assert reg.serving_version() == "nvda-v2"
    _, served = reg.load_serving()
    assert served["model_sha256"] == second["model_sha256"]
    assert served["previous_version"] == "nvda-v1" and second["mlflow_run_id"]


def test_failing_candidate_is_rejected_and_incumbent_keeps_serving(tmp_path, policy):
    reg, first, df = bootstrap(tmp_path, policy)
    incumbent, meta = reg.load_serving()
    bad = train_and_gate(df, policy=policy, registry=reg, trigger="drift", data_version="v2",
                         tracking_uri=f"file:{tmp_path / 'mlruns'}", incumbent=incumbent,
                         incumbent_version=meta["version"], candidate_factory_override=InvertedModel)
    assert bad["status"] == "REJECTED"
    assert bad["gate"]["checks"]["brier_vs_baseline"] is False
    assert reg.serving_version() == "nvda-v1"
    assert reg.load()["history"][-1]["action"] == "REJECT"


def test_blocked_retrain_is_recorded_and_resumed(tmp_path, policy, settings_factory):
    agent = Agent(settings_factory(), policy)
    small = make_ohlcv(n=150)
    res = agent.retrain({"trigger": "drift", "evidence_id": "e1", "event_id": "evt-1"}, small, "tiny")
    assert res["status"] == "BLOCKED"
    assert agent.store.get("pending_retrain")["trigger"] == "drift"
    events = agent.evidence.read("agent_events.jsonl")
    assert events[-1]["action"] == "TRAIN" and events[-1]["outcome"] == "BLOCKED_INSUFFICIENT_DATA"
    res = agent.retrain({"trigger": "drift", "evidence_id": "e1", "event_id": "evt-2"}, make_ohlcv(n=700), "ok")
    assert res["status"] == "PROMOTED" and agent.store.get("pending_retrain") is None
    actions = [e["action"] for e in agent.evidence.read("agent_events.jsonl")]
    assert actions[-3:] == ["TRAIN", "QUALITY_CHECK", "PROMOTE"]


def test_agent_reject_path_traces_reject(tmp_path, policy, settings_factory):
    agent = Agent(settings_factory(), policy)
    agent.retrain({"trigger": "bootstrap"}, make_ohlcv(n=700), "v1")
    res = agent.retrain({"trigger": "drift", "evidence_id": "e9"}, make_ohlcv(n=700), "v2",
                        candidate_factory_override=InvertedModel)
    assert res["status"] == "REJECTED" and agent.model_meta["version"] == "nvda-v1"
    assert [e["action"] for e in agent.evidence.read("agent_events.jsonl")][-1] == "REJECT"


def test_corrupted_serving_artifact_falls_back(tmp_path, policy):
    reg, _, df = bootstrap(tmp_path, policy)
    inc, meta = reg.load_serving()
    train_and_gate(df, policy=policy, registry=reg, trigger="drift", data_version="v2",
                   tracking_uri=f"file:{tmp_path / 'mlruns'}", incumbent=inc, incumbent_version=meta["version"])
    assert reg.serving_version() == "nvda-v2"
    (reg.root / "nvda-v2.joblib").write_bytes(b"corrupted")
    artifact, meta = reg.load_serving()
    assert artifact is not None and meta["version"] == "nvda-v1"
    assert reg.serving_version() == "nvda-v1" and reg.load()["history"][-1]["action"] == "ROLLBACK"


def test_manual_rollback(tmp_path, policy):
    reg, _, df = bootstrap(tmp_path, policy)
    inc, meta = reg.load_serving()
    train_and_gate(df, policy=policy, registry=reg, trigger="manual", data_version="v2",
                   tracking_uri=f"file:{tmp_path / 'mlruns'}", incumbent=inc, incumbent_version=meta["version"])
    assert reg.rollback(reason="test") == "nvda-v1"
