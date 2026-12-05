import numpy as np
import pandas as pd

from nvda.features import build_dataset, latest_feature_row, make_features, make_labels
from nvda.model import rolling_baseline, walk_forward, candidate_factories
from nvda.registry import Registry
from nvda.training import train_and_gate


def test_features_do_not_change_when_future_changes(ohlcv):
    base = make_features(ohlcv)
    future_changed = ohlcv.copy()
    future_changed.loc[400:, ["open", "high", "low", "close"]] *= 3
    future_changed.loc[400:, "volume"] *= 10
    changed = make_features(future_changed)
    pd.testing.assert_frame_equal(base.iloc[:400], changed.iloc[:400])


def test_latest_feature_row_uses_only_rows_up_to_as_of(ohlcv):
    row_a = latest_feature_row(ohlcv.iloc[:300])
    extended = pd.concat([ohlcv.iloc[:300], ohlcv.iloc[300:310].assign(close=999.0)])
    row_b = latest_feature_row(extended.iloc[:300])
    pd.testing.assert_frame_equal(row_a, row_b)


def test_labels_are_next_close_strictly_greater_ties_down():
    df = pd.DataFrame({"date": ["d1", "d2", "d3", "d4"], "close": [10.0, 11.0, 11.0, 9.0]})
    y = make_labels(df)
    assert list(y.iloc[:3]) == [1.0, 0.0, 0.0]     
    assert np.isnan(y.iloc[3])                       


def test_dataset_excludes_last_row(ohlcv):
    X, y, dates = build_dataset(ohlcv)
    assert dates.iloc[-1] < ohlcv["date"].iloc[-1]
    assert len(X) == len(y) == len(dates)


def test_walk_forward_trains_strictly_before_testing(ohlcv, policy):
    X, y, _ = build_dataset(ohlcv)
    report = walk_forward(X, y, candidate_factories()["logreg_c0.1"], policy)
    assert report["folds"]
    for fold in report["folds"]:
        assert fold["train_end"] <= fold["test_start"] < fold["test_end"]


def test_baseline_uses_only_past_labels(policy):
    y = np.array([1] * 60 + [0] * 10)
    base = rolling_baseline(y, 60, 61, policy)
    assert base[0] == 0.95   


def test_training_cutoff_never_exceeds_as_of(tmp_path, ohlcv, policy):
    reg = Registry(tmp_path / "models")
    as_of = ohlcv["date"].iloc[500]
    res = train_and_gate(ohlcv, policy=policy, registry=reg, trigger="test", data_version="t",
                         tracking_uri=f"file:{tmp_path / 'mlruns'}", incumbent=None, as_of=as_of)
    assert res["label_cutoff"] <= as_of
    meta = reg.serving_meta()
    assert meta and meta["trained_through"] <= as_of
