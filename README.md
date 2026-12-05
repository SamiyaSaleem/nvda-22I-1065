# NVDA Market Intelligence — 22I-1065

Self-operating ML service: every replay event it fetches NVDA bars, validates them, checks drift,
predicts P(next close > close) and submits one decision with a receipt. Retrains automatically on
drift, gated promotion, full evidence trail. Simulated research service, **not investment advice**.

## Architecture
```
 instructor API  <-- poll (Bearer) --  app (FastAPI :8000)
   /v1/session, /v1/bars                 agent thread: FETCH->VALIDATE->DRIFT_CHECK->PREDICT/ABSTAIN->SUBMIT
   /v1/predictions, /v1/agent-events     retrain thread: TRAIN->QUALITY_CHECK->PROMOTE|REJECT
                                         outbox thread: central evidence delivery
 app --> MLflow (:5000, sqlite + artifacts)      app <-- Prometheus (:9090) --> Alertmanager (:9093) --> Slack
 volumes: evidence (state.db, models, logs, snapshots, receipts), mlflow, prometheus, grafana (:3000)
```
Code: `src/nvda/` — `data.py` validation/hash, `features.py`, `model.py`, `training.py` gate+MLflow,
`registry.py` versions/rollback, `drift.py`, `agent.py`, `api.py`, `metrics.py`, `mock_server.py` (dev mock).

## Run
```bash
cp .env.example .env          # set ROLL_NO, SLACK_WEBHOOK_URL; replay values given by instructor
dvc pull                      # restores data/nvda.csv from the packaged remote ./dvcstore
docker compose up --build -d  # app, mlflow, prometheus, alertmanager, grafana
docker compose ps
curl localhost:8000/health ; curl localhost:8000/ready ; curl localhost:8000/agent/status
```
Replay: set `DATA_MODE=replay`, `MARKET_API_URL`, `MARKET_API_TOKEN`, `SESSION_ID` in `.env` and run the same
command. The listener starts automatically. Local rehearsal against the mock: `make up-mock` with
`MARKET_API_URL=http://mock-market:9000 MARKET_API_TOKEN=dev-token SESSION_ID=mock-01`.

## Commands
| Purpose | Command |
|---|---|
| tests (inside deployment image) | `make test` |
| train + gate + promote/reject (inside running deployment) | `make train` |
| export evidence from the volume | `make export-evidence` |
| manual rollback | `make rollback` |
| UIs | API :8000, MLflow :5000, Prometheus :9090, Alertmanager :9093, Grafana :3000 |

## Endpoints
`GET /health`, `/ready`, `/prediction/latest`, `/metrics`, `/agent/status`.
Agent states: STARTING, OFFLINE, OFFLINE_READY, LISTENING, WAITING, PROCESSING, WAITING_NEXT_EVENT,
FINISHED, AUTH_ERROR, SESSION_MISMATCH, API_UNREACHABLE. Actions: contract enum (FETCH … ERROR).

## Evidence (`/evidence` volume, exported to `evidence/runtime/`)
`predictions.jsonl`, `agent_events.jsonl`, `agent_receipts.jsonl`, `snapshots/`, `models/registry.json`,
`models/nvda-vN.joblib`, `models/candidates/`, `model_manifest.json`, `state.db`.

## Limitations
Direction of a single stock is mostly noise; expect Brier close to the baseline. Volume drift is
detected after ~11 sessions. File-based registry, single host. No guarantee of returns.
