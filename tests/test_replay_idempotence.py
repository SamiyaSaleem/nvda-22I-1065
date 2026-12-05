import socket
import threading
import time
import pytest
import requests
import uvicorn
from conftest import make_ohlcv


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def mock_market(tmp_path, monkeypatch):
    data = tmp_path / "mock.csv"
    make_ohlcv(n=500, seed=11).to_csv(data, index=False)
    env = {"MOCK_DATASET": str(data), "MOCK_SESSION_ID": "test-01", "MOCK_TOKEN": "tkn", "MOCK_ROLL_NO": "22I-1065",
           "MOCK_REPLAY_EVENTS": "5", "MOCK_WAIT_SECONDS": "8", "MOCK_OPEN_SECONDS": "5", "MOCK_GAP_SECONDS": "1",
           "MOCK_POLL_SECONDS": "0.5", "MOCK_FAULTS": "malformed:2,transient:3,duplicate:4",
           "MOCK_EVIDENCE_GRACE_SECONDS": "60"}
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    from nvda import mock_server
    mock_server.MOCK = None
    mock_server.mock()
    port = free_port()
    server = uvicorn.Server(uvicorn.Config(mock_server.app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    for _ in range(50):
        try:
            requests.get(f"http://127.0.0.1:{port}/mock/state", timeout=1)
            break
        except requests.ConnectionError:
            time.sleep(0.1)
    yield f"http://127.0.0.1:{port}", mock_server.MOCK, data
    server.should_exit = True


def test_full_replay_against_mock(mock_market, settings_factory, policy):
    url, mock, data = mock_market
    settings = settings_factory(DATA_MODE="replay", MARKET_API_URL=url, MARKET_API_TOKEN="tkn", SESSION_ID="test-01",
                                DATASET_PATH=str(data))
    from nvda.agent import Agent
    agent = Agent(settings, policy)
    thread = threading.Thread(target=agent.run, daemon=True)
    thread.start()

    # restart the agent in the middle of the session: decisions must be preserved
    deadline = time.time() + 30
    while time.time() < deadline and len(mock.predictions) < 2:
        time.sleep(0.2)
    agent.stop()
    thread.join(timeout=10)
    first_receipts = {ev: rec["receipt"]["receipt_id"] for ev, rec in mock.predictions.items()}
    agent2 = Agent(settings, policy)
    thread2 = threading.Thread(target=agent2.run, daemon=True)
    thread2.start()
    thread2.join(timeout=60)

    assert len(mock.predictions) == 5, sorted(mock.predictions)
    for ev, rid in first_receipts.items():           # unchanged after restart
        assert mock.predictions[ev]["receipt"]["receipt_id"] == rid
    malformed = mock.predictions["evt-0002"]["payload"]
    assert malformed["status"] == "ABSTAINED" and malformed["reason_code"] == "INVALID_DATA"
    assert mock.predictions["evt-0003"]["payload"]["status"] == "PREDICTED"   # survived injected 503
    assert mock.predictions["evt-0004"]["payload"]["status"] == "PREDICTED"   # duplicate older date tolerated
    assert "evt-0003" in mock.transient_done

    # identical retry -> 200 + same receipt; conflicting -> 409
    headers = {"Authorization": "Bearer tkn"}
    accepted = mock.predictions["evt-0005"]
    same = requests.post(f"{url}/v1/predictions", json=accepted["payload"], headers=headers)
    assert same.status_code == 200 and same.json()["receipt_id"] == accepted["receipt"]["receipt_id"]
    changed = {**accepted["payload"], "probability_up": 0.123, "direction": "DOWN", "status": "PREDICTED",
               "reason_code": "OK"}
    assert requests.post(f"{url}/v1/predictions", json=changed, headers=headers).status_code == 409

    # local evidence
    preds = agent2.evidence.read("predictions.jsonl")
    assert {"timestamp_utc", "roll_no", "session_id", "event_id", "attempt_no", "payload", "http_status",
            "receipt", "error"} <= set(preds[0])
    assert any(p["http_status"] == 503 for p in preds)
    actions = {e["action"] for e in agent2.evidence.read("agent_events.jsonl")}
    assert {"FETCH", "VALIDATE", "DRIFT_CHECK", "PREDICT", "SUBMIT", "ABSTAIN"} <= actions
    # every processed event has a DRIFT_CHECK delivered centrally
    central = [r["payload"] for r in mock.evidence.values()]
    drift_events = {p["event_id"] for p in central if p["action"] == "DRIFT_CHECK"}
    assert {"evt-0001", "evt-0002", "evt-0003", "evt-0004", "evt-0005"} <= drift_events
    assert agent2.evidence.read("agent_receipts.jsonl")
    assert "tkn" not in (settings.evidence_path / "predictions.jsonl").read_text()
    assert agent2.state == "FINISHED"


def test_one_decision_per_event_in_store(tmp_path):
    from nvda.store import Store
    store = Store(tmp_path / "state.db")
    assert store.create_submission("s", "evt-1", {"probability_up": 0.6})
    assert not store.create_submission("s", "evt-1", {"probability_up": 0.1})
    assert store.submission("s", "evt-1")["payload"]["probability_up"] == 0.6
