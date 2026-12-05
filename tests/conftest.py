from __future__ import annotations
import datetime as dt
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from nvda.config import load_settings  
from nvda.policy import DEFAULT_POLICY  


def make_ohlcv(n: int = 700, seed: int = 7, start: str = "2015-01-02", vol: float = 0.02,
               volume_scale: float = 1.0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    days, d = [], dt.date.fromisoformat(start)
    while len(days) < n:
        if d.weekday() < 5:
            days.append(d.isoformat())
        d += dt.timedelta(days=1)
    rets = rng.normal(0.001, vol, n)
    close = 20 * np.exp(np.cumsum(rets))
    open_ = close * np.exp(rng.normal(0, vol / 3, n))
    high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, vol / 2, n)))
    low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, vol / 2, n)))
    volume = (rng.lognormal(16, 0.3, n) * volume_scale).astype(int)
    return pd.DataFrame({"date": days, "open": open_.round(4), "high": high.round(4), "low": low.round(4),
                         "close": close.round(4), "volume": volume})


@pytest.fixture
def ohlcv() -> pd.DataFrame:
    return make_ohlcv()


@pytest.fixture
def policy():
    return DEFAULT_POLICY


@pytest.fixture
def csv_path(tmp_path, ohlcv) -> Path:
    path = tmp_path / "nvda.csv"
    ohlcv.to_csv(path, index=False)
    return path


@pytest.fixture
def settings_factory(tmp_path, csv_path):
    def _make(**overrides):
        env = {"ROLL_NO": "22I-1065", "DATA_MODE": "offline", "DATASET_PATH": str(csv_path),
               "EVIDENCE_PATH": str(tmp_path / "evidence"), "POLL_SECONDS": "1",
               "MLFLOW_TRACKING_URI": f"file:{tmp_path / 'mlruns'}"}
        env.update(overrides)
        return load_settings(env)
    return _make
