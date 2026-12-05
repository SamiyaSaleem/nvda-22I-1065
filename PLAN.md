# PLAN — NVDA Market Intelligence (22I-1065)

## v1 — initial plan (committed first, before code)
Goal: self-operating service that, for every replay OPEN event, fetches the visible NVDA bars, validates
them, checks drift, predicts P(next close > close) and submits exactly one decision before the deadline.

| Step | Deliverable | Done when |
|---|---|---|
| 1 | Repo skeleton, PLAN/DECISIONS, .env.example, .gitignore | pushed |
| 2 | Data: extract NVDA from supplied CSV, validation rules, canonical hash | tests pass |
| 3 | DVC: snapshot v1 (<=2017-06-30) and v2 (full), packaged remote `dvcstore/` | `dvc checkout` restores both |
| 4 | Features (causal), labels (next close, ties DOWN), walk-forward model selection | leakage tests pass |
| 5 | MLflow runs + file registry + quality gate + promotion/rejection/rollback | promotion tests pass |
| 6 | Drift (data + performance), retrain trigger, blocked retrain resume | drift tests pass |
| 7 | Agent (WAITING/OPEN/CLOSED/FINISHED), idempotent submissions, evidence outbox | mock replay test passes |
| 8 | FastAPI endpoints + Prometheus metrics | /health /ready /metrics work |
| 9 | Docker + Compose (app, mlflow, prometheus, alertmanager, grafana, mock profile) | `docker compose up --build -d` |
| 10 | Grafana dashboard, alert rules, Alertmanager -> Slack | Slack message received |
| 11 | GitHub Actions: tests + build + GHCR publish | green run, package visible |
| 12 | Docs, prompts.jsonl, submission.json, challenge.md, (bonus) k8s | final SHA submitted |

Risks: deadline misses (keep event path < 2 s, retrain in background), duplicate submissions (persist
before send, identical retries only), leakage (trained_through <= as_of guard), false drift alarms
(calibrate thresholds), MLflow outage (never block the agent).

## Evolution (update as you go)
- v1.1 Integration test with the mock exposed a crash when the bootstrap model had been trained on dates
  after as_of -> added causal reset at warm-up + abstain instead of crash.
- v1.2 MLflow server crashed with SQLAlchemy 2.1 -> pinned sqlalchemy 2.0.36 / alembic 1.14.0; MLflow
  client retries capped so an outage cannot stall predictions (training now 3.5 s with MLflow down).
- v1.3 Drift calibration: raw log-volume PSI gave 60–77 % false alarms (volume level trends) ->
  replaced by median relative volume (x1.8) and a sample-size-aware PSI threshold -> 1–6 % false alarms on synthetic data; 10.8 % alarm rate on real NVDA (partly genuine regime changes).
- v1.4 Full Compose stack + mock replay: 40/40 accepted, Slack alerts (data quality, submission, drift,
  candidate rejected), 3 retrains (3 promoted, 1 rejected), Brier 0.2298 vs baseline 0.2432.
