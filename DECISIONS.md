# DECISIONS — alternatives, risks, debugging, policy rationale

All criteria below are frozen in `src/nvda/policy.py` (replay ignores env overrides).

## Problem framing
Binary classification at the close of session t: y=1 if next valid close > close_t (ties DOWN).
Daily equity direction is close to a coin flip, so the target metric is the **Brier score vs the causal
base-rate baseline** (same rule the instructor uses), plus accuracy, balanced accuracy, AUC, log-loss.

## Data
- Supplied file may be `all_stocks_5yr.csv` (with `Name`) -> filter `NVDA`, drop `Name`, sort. No value edits.
- Validation (per contract): ISO date; finite positive OHLC; low<=open,close<=high; integer volume >=0
  (0 allowed); conflicting duplicate dates rejected (identical duplicates collapsed); dates after as_of
  rejected. Invalid rows are excluded and counted, never repaired/fabricated. Original snapshots are
  archived unchanged in `evidence/snapshots/`. Latest snapshot is authoritative for its covered dates;
  older valid history is kept separately (SQLite).
- Hash: canonical JSON exactly as the contract reference (`json.dumps(sort_keys, compact, allow_nan=False)`).
- DVC: v1 = rows <= 2017-06-30 (initial training snapshot), v2 = full file (changed snapshot); remote
  `./dvcstore` committed as a packaged cache so anyone can `dvc pull`.

## Features & leakage
16 causal features (1/2/3/5/10-day log returns, 5/20-day volatility and ratio, MA gaps, range, open-close,
gap, volume z-score/change, RSI14). Every feature at t uses bars <= t (tested by altering future rows).
`trained_through` = last close used as a label <= as_of (guard in payload builder).

## Model selection (walk-forward, past-only)
Candidates: base-rate(60), logistic regression C∈{0.01,0.1,1}, random forest (depth 3), HistGBM (depth 2).
5 expanding folds × 60 rows; pick lowest mean Brier. Base-rate is a candidate so the selected model is never
worse than the baseline in CV. Strongly regularised linear models usually win (low variance, calibrated).
CPU-only, < 5 s per retrain.

## Quality gate (promotion)
Holdout = most recent 60 labelled rows (never used to fit the evaluated candidate). Pass if ALL:
1. probabilities finite in [0,1]; 2. non-degenerate output (std >= 1e-4 unless base-rate model);
3. candidate Brier <= baseline Brier + 0.010; 4. candidate Brier <= incumbent Brier + 0.005.
Then refit on all labels and promote (copy to `models/nvda-vN.joblib`, sha256 verified, registry pointer
updated, MLflow tag `promoted_version`). Failing candidates are stored and logged (REJECT) and the incumbent
keeps serving. Minimum 300 labels else BLOCKED (recorded, resumed automatically on later events).
Tolerances: daily Brier noise on 60 rows is ~0.01, so a stricter rule would reject almost everything.

## Drift / bias (measured, calibrated)
- Reference = last 250 bars of the serving model's training data; current = last 40 valid bars (min 30).
- Returns: PSI (5 quantile bins) > max(0.25, χ²₀.₉₉(4)·(1/n_cur+1/n_ref)) ≈ 0.385. 0.25 is a large-sample
  rule; with 40 rows pure noise often exceeds it.
- Volatility: std ratio current/reference outside [0.5, 2.0].
- Volume: |median relative volume of last 20 sessions| > ln(1.8), relative volume = log volume minus median
  of previous 60. Raw volume PSI was rejected: 60–77 % false alarms because volume levels trend.
- Calibration: first measured on a synthetic stand-in series during development (alarm rate 1 % / 6 %).
  Re-measured on the REAL NVDA development data (287 rolling windows, reference 250 / current 40):
  alarm rate 10.8 % (psi_returns 17, volatility_ratio 16, volume_level 4). Part of this reflects genuine
  NVDA volatility regime changes in 2016-2018, not pure noise. Thresholds were NOT re-tuned afterwards
  (frozen policy); an extra alarm only costs one gated retrain (cooldown 10 events), never an unvetted
  deployment. Detection power (synthetic injection): volatility x3 100 %, x2 74 %, volume x4 100 %,
  x0.4 77-87 %, +1.5 %/day trend 62-72 %.
- Mock replay (40 events, faults + drift from event 10): drift detected ~event 20, 3 automatic retrains
  (3 promoted, 1 rejected), coverage 100 %, model Brier 0.2298 vs baseline 0.2432, accuracy 60.5 %.
- Performance/bias on matured labels (20): model Brier > baseline + 0.05 or |mean p − up-rate| > 0.25.
- Malformed data is a validation failure, not drift (validated before drift is computed).
- Actionable alert = drift becomes active, or still active after 10 events (cooldown) -> RETRAIN_REQUESTED.

## Agent & reliability
Deterministic policy with real tool calls (see `agent.py` docstring). Decision persisted (SQLite) BEFORE
sending; identical retries only; 429/503/transport retried until the deadline (Retry-After honoured);
401/403/409/422 not retried blindly; restart resumes from the store. Retraining runs in a background
thread so polling never stops. Central evidence uses a durable outbox in its own thread, so it can never
delay a prediction. Abstain only for INVALID_DATA / INSUFFICIENT_DATA / MODEL_UNAVAILABLE.

## Debugging log (found by our own tests)
1. Bootstrap model trained past as_of -> payload guard raised -> event not submitted. Fix: causal reset +
   graceful abstention.
2. MLflow 2.19 + SQLAlchemy 2.1 crash; MLflow client retries blocked the agent for minutes. Fix: pins + capped retries.
3. Volume-level drift false alarms (see above).
4. Duplicate-volume test fixture joined two unrelated price series, creating a fake jump. Fixed the fixture.

## Risks / limitations (commercial)
No guarantee of returns; probabilities near 0.5 reflect genuine uncertainty. Drift detection needs ~11
sessions for volume changes. Single-host deployment; registry is file-based. Not investment advice.
