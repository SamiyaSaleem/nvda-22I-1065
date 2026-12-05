from __future__ import annotations
import hashlib
import math
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from .policy import Policy

RANDOM_STATE = 42


class BaseRateModel:
    """Causal base-rate predictor: P(UP) = UP fraction of the last ``window`` training
    labels, clipped to [0.05, 0.95]. Same rule as the instructor's scoring baseline;
    used as a safe candidate so the selected model is never worse than it in CV."""

    def __init__(self, window: int = 60):
        self.window = window
        self.p_ = 0.5
        self.classes_ = [0, 1]

    def fit(self, X, y):
        y = np.asarray(y)
        self.p_ = float(np.clip(np.mean(y[-self.window:]) if len(y) else 0.5, 0.05, 0.95))
        return self

    def predict_proba(self, X):
        n = len(X)
        return np.column_stack([np.full(n, 1 - self.p_), np.full(n, self.p_)])


def candidate_factories() -> dict:
    """CPU-friendly candidates compared by walk-forward Brier score."""
    def logreg(c):
        return lambda: Pipeline([("scale", StandardScaler()),
                                 ("clf", LogisticRegression(C=c, max_iter=2000))])
    return {
        "base_rate_60": lambda: BaseRateModel(60),
        "logreg_c0.01": logreg(0.01),
        "logreg_c0.1": logreg(0.1),
        "logreg_c1": logreg(1.0),
        "random_forest_d3": lambda: RandomForestClassifier(
            n_estimators=150, max_depth=3, min_samples_leaf=25, random_state=RANDOM_STATE, n_jobs=1),
        "hist_gbm_d2": lambda: HistGradientBoostingClassifier(
            max_depth=2, learning_rate=0.03, max_iter=80, min_samples_leaf=40, random_state=RANDOM_STATE),
    }


def rolling_baseline(y_full: np.ndarray, start: int, end: int, policy: Policy) -> np.ndarray:
    """Instructor-style causal baseline for rows start..end-1: UP fraction of the
    previous ``baseline_window`` labels (labels strictly before the row), clipped."""
    out = []
    for i in range(start, end):
        past = y_full[max(0, i - policy.baseline_window):i]
        p = float(np.mean(past)) if len(past) else 0.5
        out.append(min(max(p, policy.baseline_clip_low), policy.baseline_clip_high))
    return np.array(out)


def safe_proba(model, X: pd.DataFrame) -> np.ndarray:
    proba = model.predict_proba(X)
    classes = list(getattr(model, "classes_", [0, 1]))
    if 1 not in classes:
        return np.zeros(len(X))
    p = proba[:, classes.index(1)]
    return np.clip(p.astype(float), 0.0, 1.0)


def score(y_true: np.ndarray, p: np.ndarray) -> dict:
    y_true = np.asarray(y_true).astype(int)
    p = np.asarray(p, dtype=float)
    pred = (p > 0.5).astype(int)
    out = {
        "n": int(len(y_true)),
        "brier": float(brier_score_loss(y_true, p)) if len(y_true) else math.nan,
        "accuracy": float(accuracy_score(y_true, pred)) if len(y_true) else math.nan,
        "up_rate": float(np.mean(y_true)) if len(y_true) else math.nan,
        "mean_prob": float(np.mean(p)) if len(p) else math.nan,
        "prob_std": float(np.std(p)) if len(p) else math.nan,
    }
    both = len(set(y_true.tolist())) == 2
    out["balanced_accuracy"] = float(balanced_accuracy_score(y_true, pred)) if both else math.nan
    out["roc_auc"] = float(roc_auc_score(y_true, p)) if both else math.nan
    out["log_loss"] = float(log_loss(y_true, np.clip(p, 1e-6, 1 - 1e-6), labels=[0, 1])) if len(y_true) else math.nan
    return out


def walk_forward(X: pd.DataFrame, y: pd.Series, factory, policy: Policy) -> dict:
    """Expanding-window evaluation: every test block lies strictly after its training rows."""
    n = len(y)
    splits = policy.cv_splits
    test = policy.cv_test_size
    first_test = n - splits * test
    if first_test < policy.min_train_labels // 2:
        splits = max(1, (n - policy.min_train_labels // 2) // test)
        first_test = n - splits * test
    y_arr = y.to_numpy()
    all_p, all_y, all_b, folds = [], [], [], []
    for k in range(splits):
        a = first_test + k * test
        b = min(a + test, n)
        if a <= 0 or b <= a:
            continue
        model = factory()
        model.fit(X.iloc[:a], y_arr[:a])
        p = safe_proba(model, X.iloc[a:b])
        base = rolling_baseline(y_arr, a, b, policy)
        folds.append({"train_end": a, "test_start": a, "test_end": b,
                      "brier": float(brier_score_loss(y_arr[a:b], p)),
                      "baseline_brier": float(brier_score_loss(y_arr[a:b], base))})
        all_p.append(p)
        all_y.append(y_arr[a:b])
        all_b.append(base)
    if not folds:
        return {"folds": [], "brier": math.nan, "baseline_brier": math.nan}
    p = np.concatenate(all_p)
    yy = np.concatenate(all_y)
    bb = np.concatenate(all_b)
    result = score(yy, p)
    result["baseline_brier"] = float(brier_score_loss(yy, bb))
    result["folds"] = folds
    return result


def select_model(X: pd.DataFrame, y: pd.Series, policy: Policy) -> tuple[str, dict]:
    reports = {name: walk_forward(X, y, factory, policy) for name, factory in candidate_factories().items()}
    best = min(reports, key=lambda name: (reports[name]["brier"], name))
    return best, reports


def save_artifact(artifact: dict, path: str | Path) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    joblib.dump(artifact, tmp)
    tmp.replace(path)
    return sha256_file(path)


def load_artifact(path: str | Path) -> dict:
    return joblib.load(path)


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def predict_probability(artifact: dict, X_row: pd.DataFrame) -> float:
    p = float(safe_proba(artifact["estimator"], X_row[artifact["features"]])[0])
    if not math.isfinite(p) or not 0.0 <= p <= 1.0:
        raise ValueError(f"model produced invalid probability {p}")
    return p
