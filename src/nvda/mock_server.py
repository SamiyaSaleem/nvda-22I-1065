from __future__ import annotations
import copy
import datetime as dt
import json
import math
import os
import threading
import time
import uuid
import numpy as np
from fastapi import FastAPI, Header, Request
from fastapi.responses import JSONResponse
from .contract import validate_prediction_payload
from .data import df_to_bars, load_csv, validate_bars

LOCK = threading.Lock()


def _now_iso(ts: float) -> str:
    return dt.datetime.fromtimestamp(ts, dt.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _parse_faults(raw: str) -> dict[str, set[int]]:
    faults: dict[str, set[int]] = {}
    for part in filter(None, (p.strip() for p in raw.split(","))):
        name, _, k = part.partition(":")
        faults.setdefault(name, set()).add(int(k))
    return faults


class MockMarket:
    def __init__(self):
        self.session_id = os.getenv("MOCK_SESSION_ID", "mock-01")
        self.token = os.getenv("MOCK_TOKEN", "dev-token")
        self.roll_no = os.getenv("MOCK_ROLL_NO", "")
        self.n_events = int(os.getenv("MOCK_REPLAY_EVENTS", "30"))
        self.wait_s = float(os.getenv("MOCK_WAIT_SECONDS", "20"))
        self.open_s = float(os.getenv("MOCK_OPEN_SECONDS", "20"))
        self.gap_s = float(os.getenv("MOCK_GAP_SECONDS", "5"))
        self.poll_s = float(os.getenv("MOCK_POLL_SECONDS", "2"))
        self.evidence_grace = float(os.getenv("MOCK_EVIDENCE_GRACE_SECONDS", "600"))
        self.faults = _parse_faults(os.getenv("MOCK_FAULTS", "malformed:3,duplicate:6,transient:4,drift:10"))
        bars = validate_bars(df_to_bars(load_csv(os.getenv("MOCK_DATASET", "/data/nvda.csv")))).valid
        rows = df_to_bars(bars)
        self.warmup = rows[: -(self.n_events + 1)]
        self.replay = self._apply_drift(rows[-(self.n_events + 1):])
        self.start = time.time()
        self.predictions: dict[str, dict] = {}
        self.evidence: dict[str, dict] = {}
        self.transient_done: set[str] = set()

    def _apply_drift(self, rows: list[dict]) -> list[dict]:
        if not self.faults.get("drift"):
            return rows
        k0 = min(self.faults["drift"]) - 1          
        out = copy.deepcopy(rows)
        new_close = out[k0 - 1]["close"] if k0 > 0 else out[0]["close"]
        for i in range(max(k0, 1), len(out)):
            r = math.log(rows[i]["close"] / rows[i - 1]["close"]) * 3.0
            new_close = new_close * math.exp(r)
            ratio = new_close / rows[i]["close"]
            for key in ("open", "high", "low", "close"):
                out[i][key] = round(rows[i][key] * ratio, 4)
            out[i]["volume"] = int(rows[i]["volume"] * 4)
        return out

    def phase(self, now: float | None = None) -> dict:
        now = time.time() if now is None else now
        t = now - self.start
        base = {"session_id": self.session_id, "symbol": "NVDA", "mode": "REPLAY", "poll_seconds": self.poll_s,
                "evidence_deadline_utc": None}
        if t < self.wait_s:
            return {**base, "phase": "WAITING", "as_of": None, "next_session": None, "event_id": None,
                    "deadline_utc": None, "_k": 0}
        cycle = self.open_s + self.gap_s
        k = int((t - self.wait_s) // cycle) + 1
        if k > self.n_events:
            finished_at = self.start + self.wait_s + self.n_events * cycle
            return {**base, "phase": "FINISHED", "as_of": self.replay[self.n_events]["date"], "next_session": None,
                    "event_id": None, "deadline_utc": None, "_k": self.n_events + 1,
                    "evidence_deadline_utc": _now_iso(finished_at + self.evidence_grace)}
        opened = self.start + self.wait_s + (k - 1) * cycle
        deadline = opened + self.open_s
        phase = "OPEN" if now < deadline else "CLOSED"
        return {**base, "phase": phase, "as_of": self.replay[k - 1]["date"], "next_session": self.replay[k]["date"],
                "event_id": f"evt-{k:04d}", "deadline_utc": _now_iso(deadline), "_k": k}

    def visible_bars(self, k: int) -> list[dict]:
        if k == 0:
            return copy.deepcopy(self.warmup)
        released = copy.deepcopy(self.warmup + self.replay[:k])
        if k in self.faults.get("malformed", set()):
            released[-1]["close"] = None
        if k in self.faults.get("negvol", set()):
            released[-1]["volume"] = -100
        if k in self.faults.get("duplicate", set()) and len(released) > 5:
            dup = dict(released[-5])
            dup["close"] = round(dup["close"] * 1.01, 4)
            released.insert(len(released) - 3, dup)
        return released


MOCK: MockMarket | None = None
app = FastAPI(title="MOCK instructor market API (development only)")


def mock() -> MockMarket:
    global MOCK
    if MOCK is None:
        MOCK = MockMarket()
    return MOCK


def _err(status: int, code: str, message: str, headers: dict | None = None):
    return JSONResponse(status_code=status, content={"error_code": code, "message": message}, headers=headers)


def _auth(m: MockMarket, authorization: str | None):
    if authorization != f"Bearer {m.token}":
        return _err(401, "UNAUTHORIZED", "invalid credentials")
    return None


@app.get("/v1/session")
def session(authorization: str | None = Header(default=None)):
    m = mock()
    if (e := _auth(m, authorization)):
        return e
    return {k: v for k, v in m.phase().items() if not k.startswith("_")}


@app.get("/v1/bars")
def bars(limit: int = 750, authorization: str | None = Header(default=None)):
    m = mock()
    if (e := _auth(m, authorization)):
        return e
    if not 1 <= limit <= 1500:
        return _err(422, "INVALID_LIMIT", "limit must be 1..1500")
    p = m.phase()
    k = p["_k"]
    rows = m.visible_bars(min(k, m.n_events + 1) if p["phase"] != "WAITING" else 0)
    return {"session_id": m.session_id, "event_id": p["event_id"], "as_of": p["as_of"], "bars": rows[-limit:]}


@app.post("/v1/predictions")
async def predictions(request: Request, authorization: str | None = Header(default=None)):
    m = mock()
    if (e := _auth(m, authorization)):
        return e
    try:
        payload = await request.json()
    except json.JSONDecodeError:
        return _err(422, "INVALID_JSON", "body is not JSON")
    errors = validate_prediction_payload(payload) if isinstance(payload, dict) else ["not an object"]
    if errors:
        return _err(422, "INVALID_PAYLOAD", "; ".join(errors))
    if payload["session_id"] != m.session_id or (m.roll_no and payload["roll_no"] != m.roll_no):
        return _err(403, "IDENTITY_MISMATCH", "session/roll mismatch")
    with LOCK:
        ev = payload["event_id"]
        if ev in m.predictions:
            rec = m.predictions[ev]
            if rec["payload"] == payload:
                return JSONResponse(status_code=200, content=rec["receipt"])
            return _err(409, "CONFLICT", "a different payload was already accepted for this event")
        p = m.phase()
        if p["phase"] != "OPEN" or p["event_id"] != ev:
            return _err(409, "EVENT_CLOSED", "event is not open")
        if payload["as_of"] != p["as_of"] or payload["target_date"] != p["next_session"]:
            return _err(422, "DATE_MISMATCH", "as_of/target_date do not match the event")
        k = p["_k"]
        if k in m.faults.get("transient", set()) and ev not in m.transient_done:
            m.transient_done.add(ev)
            return _err(503, "UNAVAILABLE", "temporary failure (injected)", headers={"Retry-After": "1"})
        receipt = {"receipt_id": uuid.uuid4().hex, "accepted_at": _now_iso(time.time()), "status": "ACCEPTED"}
        m.predictions[ev] = {"payload": payload, "receipt": receipt, "k": k}
        return JSONResponse(status_code=201, content=receipt)


@app.post("/v1/agent-events")
async def agent_events(request: Request, authorization: str | None = Header(default=None)):
    m = mock()
    if (e := _auth(m, authorization)):
        return e
    raw = await request.body()
    if len(raw) > 64 * 1024:
        return _err(413, "TOO_LARGE", "max 64 KiB")
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        return _err(422, "INVALID_JSON", "body is not JSON")
    required = {"schema_version", "roll_no", "session_id", "event_id", "evidence_id", "timestamp_utc", "action",
                "outcome", "model_version", "details"}
    if not isinstance(payload, dict) or set(payload) != required or not isinstance(payload.get("details"), dict):
        return _err(422, "INVALID_PAYLOAD", "keys/details invalid")
    if payload["session_id"] != m.session_id:
        return _err(403, "IDENTITY_MISMATCH", "session mismatch")
    with LOCK:
        eid = payload["evidence_id"]
        if eid in m.evidence:
            rec = m.evidence[eid]
            if rec["payload"] == payload:
                return JSONResponse(status_code=200, content=rec["receipt"])
            return _err(409, "CONFLICT", "evidence_id reused with different content")
        receipt = {"receipt_id": uuid.uuid4().hex, "accepted_at": _now_iso(time.time()), "status": "ACCEPTED"}
        m.evidence[eid] = {"payload": payload, "receipt": receipt}
        return JSONResponse(status_code=201, content=receipt)


@app.get("/mock/state")
def state():
    m = mock()
    p = m.phase()
    actions: dict[str, int] = {}
    for rec in m.evidence.values():
        actions[rec["payload"]["action"]] = actions.get(rec["payload"]["action"], 0) + 1
    return {"phase": p, "accepted_predictions": len(m.predictions), "evidence": len(m.evidence),
            "evidence_by_action": actions, "faults": {k: sorted(v) for k, v in m.faults.items()}}


@app.get("/mock/score")
def score():
    """Truth from the released (clean) replay rows; same scoring idea as the instructor rubric."""
    m = mock()
    rows = m.warmup + m.replay
    closes = [r["close"] for r in rows]
    bad = m.faults.get("malformed", set()) | m.faults.get("negvol", set())
    out, briers, base_briers, hits = [], [], [], []
    for k in range(1, m.n_events + 1):
        i = len(m.warmup) + k - 1
        truth = int(closes[i + 1] > closes[i])
        labels = [int(closes[j + 1] > closes[j]) for j in range(max(0, i - 60), i)]
        base = min(max(float(np.mean(labels)), 0.05), 0.95)
        rec = m.predictions.get(f"evt-{k:04d}")
        prob = rec["payload"]["probability_up"] if rec else None
        clean = k not in bad
        loss = (prob - truth) ** 2 if prob is not None else 1.0
        if clean:
            briers.append(loss)
            base_briers.append((base - truth) ** 2)
            if prob is not None:
                hits.append(int((prob > 0.5) == bool(truth)))
        out.append({"event": k, "truth": truth, "prob": prob, "status": rec["payload"]["status"] if rec else "MISSED",
                    "clean": clean})
    mb, bb = float(np.mean(briers)), float(np.mean(base_briers))
    skill = 2 * min(max(1 - mb / bb, 0), 1) if bb > 0 else (2.0 if mb == 0 else 0.0)
    return {"model_mean_brier": mb, "baseline_mean_brier": bb, "skill_points_of_2": skill,
            "accuracy": float(np.mean(hits)) if hits else None,
            "coverage": len(m.predictions) / m.n_events, "events": out}
