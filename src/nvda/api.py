from __future__ import annotations
import logging
import os
import threading
from contextlib import asynccontextmanager
from fastapi import FastAPI, Response
from fastapi.responses import JSONResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from .agent import Agent
from .config import ConfigError, load_settings
from .policy import load_policy

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"),
                    format='{"ts":"%(asctime)s","level":"%(levelname)s","logger":"%(name)s","msg":"%(message)s"}')
log = logging.getLogger("nvda.api")

STATE: dict = {"agent": None, "config_error": None, "roll_no": os.getenv("ROLL_NO")}


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        settings = load_settings()
        policy = load_policy(settings.data_mode)
        log.info("starting with settings %s", settings.redacted())
        agent = Agent(settings, policy)
        STATE["agent"] = agent
        if os.getenv("AGENT_AUTOSTART", "true").lower() in {"1", "true", "yes", "on"}:
            threading.Thread(target=agent.run, name="agent", daemon=True).start()
    except ConfigError as exc:
        STATE["config_error"] = str(exc)
        log.critical("CONFIGURATION ERROR: %s", exc)
    yield
    if STATE["agent"]:
        STATE["agent"].stop()


app = FastAPI(title="NVDA Market Intelligence", version="1.0.0", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok", "roll_no": STATE["roll_no"]}


@app.get("/ready")
def ready():
    agent: Agent | None = STATE["agent"]
    if agent is None or not agent.model_ready():
        return JSONResponse(status_code=503, content={
            "ready": False, "model_version": None,
            "reason": STATE["config_error"] or ("model not loaded yet" if agent else "agent not started")})
    return {"ready": True, "model_version": agent.model_meta.get("version"), "state": agent.state}


@app.get("/prediction/latest")
def latest():
    agent: Agent | None = STATE["agent"]
    payload = agent.latest_prediction() if agent else None
    if not payload:
        return JSONResponse(status_code=404, content={"error_code": "NO_PREDICTION",
                                                      "message": "no prediction attempted yet"})
    return payload


@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/agent/status")
def agent_status():
    agent: Agent | None = STATE["agent"]
    if agent is None:
        return {"roll_no": STATE["roll_no"], "last_event_id": None, "state": "CONFIG_ERROR",
                "last_action": None, "model_version": None, "drift_detected": False, "last_receipt_id": None,
                "error": STATE["config_error"]}
    return agent.status()
