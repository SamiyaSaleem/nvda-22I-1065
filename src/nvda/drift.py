from __future__ import annotations
import math
import numpy as np
import pandas as pd
from scipy.stats import chi2, ks_2samp
from .features import log_returns, log_volume
from .policy import Policy


def psi(reference: np.ndarray, current: np.ndarray, bins: int = 5) -> float:
    """Population Stability Index with quantile bins taken from the reference sample."""
    reference = np.asarray(reference, dtype=float)
    current = np.asarray(current, dtype=float)
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(reference, edges)[0] / len(reference)
    a = np.histogram(current, edges)[0] / len(current)
    e = np.clip(e, 1e-4, None)
    a = np.clip(a, 1e-4, None)
    return float(np.sum((a - e) * np.log(a / e)))


def effective_psi_threshold(n_ref: int, n_cur: int, policy: Policy) -> float:
    """PSI 0.25 is a large-sample rule of thumb. For n observations PSI ~ chi2(bins-1) * (1/n_cur + 1/n_ref)
    under no change, so we never alarm below the 99% sampling-noise bound."""
    noise = chi2.ppf(policy.psi_noise_confidence, policy.psi_bins - 1) * (1 / max(n_cur, 1) + 1 / max(n_ref, 1))
    return float(max(policy.psi_threshold, noise))


def relative_volume(history: pd.DataFrame, window: int) -> np.ndarray:
    """log volume minus the median of the previous ``window`` log volumes (level-free volume)."""
    lv = pd.Series(log_volume(history))
    return (lv - lv.shift(1).rolling(window, min_periods=window // 3).median()).to_numpy()


def data_drift(reference: dict | None, history: pd.DataFrame, policy: Policy) -> dict:
    """Compare the serving model's training reference window with the latest visible window."""
    window = history.tail(policy.drift_current_size + 1)
    cur_ret = log_returns(window)
    cur_vol = log_volume(window.tail(policy.drift_current_size))
    out = {
        "method": "PSI(log returns, log volume) + std ratio of returns; KS p-values informational",
        "reference_window": None, "current_window": None,
        "n_reference": 0, "n_current": int(len(cur_ret)),
        "thresholds": {"psi_min": policy.psi_threshold, "vol_ratio_high": policy.vol_ratio_high,
                       "vol_ratio_low": policy.vol_ratio_low, "volume_level": policy.volume_level_threshold,
                       "min_current": policy.drift_min_current},
    }
    if not reference or not reference.get("returns"):
        return {**out, "status": "NO_REFERENCE", "detected": False}
    ref_ret = np.asarray(reference["returns"], dtype=float)
    ref_vol = np.asarray(reference["log_volume"], dtype=float)
    out["n_reference"] = int(len(ref_ret))
    out["reference_window"] = [reference.get("first_date"), reference.get("last_date")]
    if len(window):
        out["current_window"] = [str(window["date"].iloc[0]), str(window["date"].iloc[-1])]
    if len(cur_ret) < policy.drift_min_current or len(ref_ret) < policy.drift_min_current:
        return {**out, "status": "INSUFFICIENT", "detected": False}

    psi_thr = effective_psi_threshold(len(ref_ret), len(cur_ret), policy)
    psi_ret = psi(ref_ret, cur_ret, policy.psi_bins)
    psi_vol = psi(ref_vol, cur_vol, policy.psi_bins)            
    ref_std = float(np.std(ref_ret, ddof=1))
    vol_ratio = float(np.std(cur_ret, ddof=1) / ref_std) if ref_std > 0 else math.inf
    rvol = relative_volume(history, policy.volume_trailing_window)[-policy.volume_level_window:]
    rvol = rvol[np.isfinite(rvol)]
    volume_level = float(np.median(rvol)) if len(rvol) else 0.0
    ks_ret = ks_2samp(ref_ret, cur_ret)
    ks_vol = ks_2samp(ref_vol, cur_vol)
    reasons = []
    if psi_ret > psi_thr:
        reasons.append("psi_returns")
    if vol_ratio > policy.vol_ratio_high or vol_ratio < policy.vol_ratio_low:
        reasons.append("volatility_ratio")
    if abs(volume_level) > policy.volume_level_threshold:
        reasons.append("volume_level")
    out["thresholds"]["psi_effective"] = psi_thr
    return {**out, "status": "DETECTED" if reasons else "OK", "detected": bool(reasons),
            "reasons": reasons, "psi_returns": psi_ret, "psi_log_volume": psi_vol,
            "vol_ratio": vol_ratio, "volume_level": volume_level, "ks_returns_p": float(ks_ret.pvalue),
            "ks_log_volume_p": float(ks_vol.pvalue),
            "statistic": psi_ret, "threshold": psi_thr}


def performance_drift(matured: list[dict], policy: Policy) -> dict:
    """matured: dicts with probability_up, baseline_prob, outcome (0/1), newest last."""
    recent = [m for m in matured if m.get("probability_up") is not None][-policy.perf_window:]
    out = {"method": "rolling Brier vs causal baseline + calibration bias on matured labels",
           "n_matured": len(recent),
           "thresholds": {"brier_margin": policy.perf_brier_margin, "bias": policy.perf_bias_threshold,
                          "min_matured": policy.perf_min_matured, "window": policy.perf_window}}
    if len(recent) < policy.perf_min_matured:
        return {**out, "status": "INSUFFICIENT", "detected": False}
    p = np.array([m["probability_up"] for m in recent], dtype=float)
    yv = np.array([m["outcome"] for m in recent], dtype=float)
    b = np.array([m.get("baseline_prob", 0.5) for m in recent], dtype=float)
    model_brier = float(np.mean((p - yv) ** 2))
    base_brier = float(np.mean((b - yv) ** 2))
    bias = float(np.mean(p) - np.mean(yv))
    reasons = []
    if model_brier > base_brier + policy.perf_brier_margin:
        reasons.append("brier_worse_than_baseline")
    if abs(bias) > policy.perf_bias_threshold:
        reasons.append("calibration_bias")
    return {**out, "status": "DETECTED" if reasons else "OK", "detected": bool(reasons),
            "reasons": reasons, "model_brier": model_brier, "baseline_brier": base_brier,
            "bias": bias, "accuracy": float(np.mean((p > 0.5) == (yv == 1)))}
