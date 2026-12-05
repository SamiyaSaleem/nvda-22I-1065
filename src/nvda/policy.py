from __future__ import annotations
import logging
import os
from dataclasses import asdict, dataclass, replace

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Policy:
    min_history_bars: int = 25          
    min_train_labels: int = 300         
    holdout_size: int = 60              
    cv_splits: int = 5                  
    cv_test_size: int = 60
    baseline_window: int = 60           
    baseline_clip_low: float = 0.05
    baseline_clip_high: float = 0.95
    gate_max_brier_over_baseline: float = 0.010   
    gate_max_brier_over_incumbent: float = 0.005  
    gate_min_prob_std: float = 1e-4     
    drift_reference_size: int = 250     
    drift_current_size: int = 40        
    drift_min_current: int = 30         
    psi_bins: int = 5
    psi_threshold: float = 0.25         
    psi_noise_confidence: float = 0.99  
    vol_ratio_high: float = 2.0         
    vol_ratio_low: float = 0.5
    volume_trailing_window: int = 60    
    volume_level_window: int = 20       
    volume_level_threshold: float = 0.5878  
    perf_window: int = 20
    perf_min_matured: int = 20
    perf_brier_margin: float = 0.05     
    perf_bias_threshold: float = 0.25   
    retrain_cooldown_events: int = 10   

    def as_dict(self) -> dict:
        return asdict(self)


DEFAULT_POLICY = Policy()

_OFFLINE_OVERRIDABLE = {
    "DRIFT_PSI_THRESHOLD": ("psi_threshold", float),
    "DRIFT_CURRENT_SIZE": ("drift_current_size", int),
    "DRIFT_REFERENCE_SIZE": ("drift_reference_size", int),
}


def load_policy(data_mode: str, env: dict | None = None) -> Policy:
    env = os.environ if env is None else env
    policy = DEFAULT_POLICY
    requested = {k: env.get(k) for k in _OFFLINE_OVERRIDABLE if env.get(k)}
    if not requested:
        return policy
    if data_mode != "offline":
        log.warning("Ignoring policy overrides %s: decision criteria are frozen in replay mode",
                    sorted(requested))
        return policy
    changes = {}
    for key, raw in requested.items():
        field, cast = _OFFLINE_OVERRIDABLE[key]
        changes[field] = cast(raw)
    log.warning("Offline policy overrides applied: %s", changes)
    return replace(policy, **changes)
