from __future__ import annotations
import numpy as np
import pandas as pd

FEATURES = [
    "ret_1", "ret_2", "ret_3", "ret_5", "ret_10",
    "vol_5", "vol_20", "vol_ratio",
    "ma_gap_10", "ma_gap_20",
    "hl_range", "oc_ret", "gap",
    "logvol_z20", "logvol_chg",
    "rsi_14",
]
MAX_LOOKBACK = 20


def _rsi(close: pd.Series, n: int = 14) -> pd.Series:
    diff = close.diff()
    up = diff.clip(lower=0).rolling(n).mean()
    down = (-diff.clip(upper=0)).rolling(n).mean()
    rs = up / down.replace(0, np.nan)
    rsi = 100 - 100 / (1 + rs)
    return rsi.fillna(100.0).where(down.notna())


def make_features(df: pd.DataFrame) -> pd.DataFrame:
    """df: valid bars sorted ascending by date. Returns a frame indexed like df."""
    close = df["close"].astype(float)
    open_ = df["open"].astype(float)
    high = df["high"].astype(float)
    low = df["low"].astype(float)
    logvol = np.log1p(df["volume"].astype(float))
    ret = np.log(close / close.shift(1))

    out = pd.DataFrame(index=df.index)
    out["ret_1"] = ret
    out["ret_2"] = ret.shift(1)
    out["ret_3"] = ret.shift(2)
    out["ret_5"] = np.log(close / close.shift(5))
    out["ret_10"] = np.log(close / close.shift(10))
    out["vol_5"] = ret.rolling(5).std()
    out["vol_20"] = ret.rolling(20).std()
    out["vol_ratio"] = out["vol_5"] / out["vol_20"].replace(0, np.nan)
    out["ma_gap_10"] = close / close.rolling(10).mean() - 1
    out["ma_gap_20"] = close / close.rolling(20).mean() - 1
    out["hl_range"] = (high - low) / close
    out["oc_ret"] = np.log(close / open_)
    out["gap"] = np.log(open_ / close.shift(1))
    lv_mean = logvol.rolling(20).mean()
    lv_std = logvol.rolling(20).std().replace(0, np.nan)
    out["logvol_z20"] = ((logvol - lv_mean) / lv_std).fillna(0.0).where(lv_mean.notna())
    out["logvol_chg"] = logvol - logvol.shift(1)
    out["rsi_14"] = _rsi(close) / 100.0
    out = out.replace([np.inf, -np.inf], np.nan)
    return out[FEATURES]


def make_labels(df: pd.DataFrame) -> pd.Series:
    close = df["close"].astype(float)
    nxt = close.shift(-1)
    label = (nxt > close).astype(float)
    label[nxt.isna()] = np.nan
    return label


def build_dataset(df: pd.DataFrame):
    """Return X, y, dates for rows that have full features AND a known label.

    ``dates`` is the decision date t; the label uses the close of the next row.
    """
    feats = make_features(df)
    labels = make_labels(df)
    mask = feats.notna().all(axis=1) & labels.notna()
    X = feats[mask].reset_index(drop=True)
    y = labels[mask].astype(int).reset_index(drop=True)
    dates = df.loc[mask, "date"].reset_index(drop=True)
    return X, y, dates


def latest_feature_row(df: pd.DataFrame) -> pd.DataFrame | None:
    """Feature row for the last bar (the prediction input); None if incomplete."""
    if len(df) < MAX_LOOKBACK + 1:
        return None
    feats = make_features(df.tail(MAX_LOOKBACK + 30).reset_index(drop=True))
    row = feats.tail(1)
    if row.isna().any(axis=1).iloc[0]:
        return None
    return row.reset_index(drop=True)


def log_returns(df: pd.DataFrame) -> np.ndarray:
    close = df["close"].astype(float).to_numpy()
    if len(close) < 2:
        return np.array([])
    return np.diff(np.log(close))


def log_volume(df: pd.DataFrame) -> np.ndarray:
    return np.log1p(df["volume"].astype(float).to_numpy())
