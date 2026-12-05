import numpy as np
import pandas as pd

from conftest import make_ohlcv
from nvda.drift import data_drift, performance_drift, psi
from nvda.features import log_returns, log_volume


def reference_of(df, policy):
    return {"returns": log_returns(df)[-policy.drift_reference_size:].tolist(),
            "log_volume": log_volume(df)[-policy.drift_reference_size:].tolist(),
            "first_date": df["date"].iloc[0], "last_date": df["date"].iloc[-1]}


def test_psi_zero_for_identical_and_large_for_shift():
    rng = np.random.default_rng(0)
    a = rng.normal(0, 1, 5000)
    assert psi(a, a) < 1e-9
    assert psi(a, rng.normal(2, 1, 500)) > 0.25


def test_no_drift_on_same_regime(policy):
    df = make_ohlcv(n=700, seed=3)
    res = data_drift(reference_of(df.iloc[:600], policy), df, policy)
    assert res["status"] == "OK" and not res["detected"]


def test_false_alarm_rate_is_low_on_stationary_data(policy):
    alarms = 0
    for seed in range(40):
        df = make_ohlcv(n=400, seed=100 + seed)
        alarms += data_drift(reference_of(df.iloc[:330], policy), df, policy)["detected"]
    assert alarms / 40 <= 0.10


def test_volatility_shift_detected(policy):
    ref = make_ohlcv(n=600, seed=5)
    shifted = make_ohlcv(n=60, seed=6, start="2018-01-01", vol=0.06)
    shifted[["open", "high", "low", "close"]] *= ref["close"].iloc[-1] / shifted["close"].iloc[0]
    hist = pd.concat([ref, shifted], ignore_index=True)
    res = data_drift(reference_of(ref, policy), hist, policy)
    assert res["detected"] and ("volatility_ratio" in res["reasons"] or "psi_returns" in res["reasons"])


def test_volume_shift_detected(policy):
    ref = make_ohlcv(n=600, seed=5)
    new = make_ohlcv(n=15, seed=8, start="2018-01-01", volume_scale=4)
    new[["open", "high", "low", "close"]] *= ref["close"].iloc[-1] / new["close"].iloc[0]  
    hist = pd.concat([ref, new], ignore_index=True)
    res = data_drift(reference_of(ref, policy), hist, policy)
    assert res["detected"] and res["reasons"] == ["volume_level"]


def test_slow_volume_trend_is_not_drift(policy):
    df = make_ohlcv(n=700, seed=9)
    df["volume"] = (df["volume"] * np.exp(np.linspace(0, 1.2, len(df)))).astype(int)  
    res = data_drift(reference_of(df.iloc[:640], policy), df, policy)
    assert "volume_level" not in res["reasons"]


def test_psi_threshold_accounts_for_small_samples(policy):
    from nvda.drift import effective_psi_threshold
    assert effective_psi_threshold(250, 40, policy) > policy.psi_threshold
    assert abs(effective_psi_threshold(100000, 100000, policy) - policy.psi_threshold) < 1e-9


def test_insufficient_current_window(policy):
    df = make_ohlcv(n=20)
    res = data_drift(reference_of(make_ohlcv(n=600), policy), df, policy)
    assert res["status"] == "INSUFFICIENT" and not res["detected"]


def test_performance_drift_needs_matured_labels(policy):
    few = [{"probability_up": 0.9, "baseline_prob": 0.5, "outcome": 0}] * 5
    assert performance_drift(few, policy)["status"] == "INSUFFICIENT"
    bad = [{"probability_up": 0.9, "baseline_prob": 0.5, "outcome": 0}] * 25
    res = performance_drift(bad, policy)
    assert res["detected"] and "brier_worse_than_baseline" in res["reasons"]
