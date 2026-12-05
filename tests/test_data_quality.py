import pandas as pd
from nvda.data import canonical_sha256, df_to_bars, load_csv, merge_history, validate_bars

GOOD = {"date": "2025-03-06", "open": 120.0, "high": 124.0, "low": 119.0, "close": 123.0, "volume": 210000000}


def bars_with(**changes):
    prev = {"date": "2025-03-05", "open": 119.0, "high": 122.0, "low": 118.0, "close": 120.0, "volume": 200000000}
    return [prev, {**GOOD, **changes}]


def reasons(bars):
    report = validate_bars(bars)
    return {r for item in report.invalid for r in item["reasons"]}, report


def test_clean_snapshot_is_valid():
    found, report = reasons(bars_with())
    assert not found and report.n_valid == 2 and report.is_date_valid("2025-03-06")


def test_null_close_rejected():
    found, report = reasons(bars_with(close=None))
    assert "close_not_finite_number" in found and not report.is_date_valid("2025-03-06")


def test_negative_and_fractional_volume_rejected():
    assert "volume_negative" in reasons(bars_with(volume=-5))[0]
    assert "volume_fractional" in reasons(bars_with(volume=10.5))[0]


def test_zero_volume_and_integral_float_allowed():
    assert not reasons(bars_with(volume=0))[0]
    assert not reasons(bars_with(volume=210000000.0))[0]


def test_invalid_ohlc_rejected():
    assert "close_outside_low_high" in reasons(bars_with(close=130.0))[0]
    assert "low_above_high" in reasons(bars_with(low=125.0, high=124.0))[0]
    assert "open_not_positive" in reasons(bars_with(open=-1.0))[0]
    assert "high_not_finite_number" in reasons(bars_with(high=float("inf")))[0]


def test_invalid_date_rejected():
    assert "invalid_date" in reasons(bars_with(date="2025-02-30"))[0]
    assert "invalid_date" in reasons(bars_with(date="06/03/2025"))[0]


def test_conflicting_duplicate_date_rejected_identical_duplicate_collapsed():
    found, report = reasons(bars_with() + [{**GOOD, "close": 122.0}])
    assert "duplicate_date_conflict" in found and not report.is_date_valid("2025-03-06")
    found, report = reasons(bars_with() + [dict(GOOD)])
    assert not found and report.n_valid == 2 and report.duplicate_dates == ["2025-03-06"]


def test_unsorted_snapshot_is_sorted_not_rejected():
    found, report = reasons(list(reversed(bars_with())))
    assert not found and report.was_unsorted and list(report.valid["date"]) == ["2025-03-05", "2025-03-06"]


def test_load_csv_filters_multi_ticker_file(tmp_path, ohlcv):
    multi = pd.concat([ohlcv.assign(Name="AAL"), ohlcv.assign(Name="NVDA", close=ohlcv["close"] * 2)])
    path = tmp_path / "all_stocks_5yr.csv"
    multi.to_csv(path, index=False)
    df = load_csv(path, "NVDA")
    assert list(df.columns) == ["date", "open", "high", "low", "close", "volume"]
    assert len(df) == len(ohlcv) and df["close"].iloc[0] == ohlcv["close"].iloc[0] * 2


def test_canonical_hash_is_order_independent_and_matches_reference():
    import hashlib
    import json
    bars = bars_with()
    ref = hashlib.sha256(json.dumps(sorted(bars, key=lambda b: b["date"]), sort_keys=True, separators=(",", ":"),
                                    ensure_ascii=False, allow_nan=False).encode()).hexdigest()
    assert canonical_sha256(bars) == canonical_sha256(list(reversed(bars))) == ref
    assert canonical_sha256([{**GOOD, "close": float("nan")}]) is None


def test_snapshot_is_authoritative_for_covered_dates(ohlcv):
    stored = ohlcv.head(30)
    snap = df_to_bars(ohlcv.iloc[20:31])
    snap[0]["close"] = None                       
    report = validate_bars(snap)
    merged = merge_history(stored, report.valid, [b["date"] for b in snap])
    assert snap[0]["date"] not in set(merged["date"])          
    assert set(ohlcv["date"].head(20)) <= set(merged["date"])  
    assert merged["date"].is_monotonic_increasing and merged["date"].is_unique
