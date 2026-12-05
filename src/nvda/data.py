from __future__ import annotations
import datetime as dt
import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
import pandas as pd

REQUIRED_COLUMNS = ["date", "open", "high", "low", "close", "volume"]
PRICE_COLUMNS = ["open", "high", "low", "close"]


def load_csv(path: str | Path, symbol: str = "NVDA") -> pd.DataFrame:
    """Load the development CSV.

    Accepts either the pure NVDA file (date,open,high,low,close,volume) or the
    multi-ticker ``all_stocks_5yr.csv`` layout with an extra ``Name`` column,
    in which case only ``symbol`` rows are kept. Values are NOT validated here.
    """
    df = pd.read_csv(path, dtype={"date": str})
    df.columns = [c.strip().lower() for c in df.columns]
    if "name" in df.columns:
        df = df[df["name"].astype(str).str.upper() == symbol.upper()]
        if df.empty:
            raise ValueError(f"No rows for symbol {symbol} in {path}")
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"CSV is missing required columns: {missing}")
    return df[REQUIRED_COLUMNS].reset_index(drop=True)


def df_to_bars(df: pd.DataFrame) -> list[dict]:
    """Convert a raw DataFrame to JSON-like bars (NaN -> None)."""
    bars = []
    for row in df.to_dict(orient="records"):
        bar = {}
        for key in REQUIRED_COLUMNS:
            value = row.get(key)
            if isinstance(value, float) and math.isnan(value):
                value = None
            elif key == "volume" and isinstance(value, float) and value.is_integer():
                value = int(value)
            elif hasattr(value, "item"):          
                value = value.item()
            bar[key] = value
        bars.append(bar)
    return bars


def _is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _valid_date(value) -> bool:
    if not isinstance(value, str) or len(value) != 10:
        return False
    try:
        dt.date.fromisoformat(value)
    except ValueError:
        return False
    return True


def check_bar(bar) -> list[str]:
    """Return the list of contract violations for one bar (empty = valid)."""
    if not isinstance(bar, dict):
        return ["not_an_object"]
    problems = []
    if not _valid_date(bar.get("date")):
        problems.append("invalid_date")
    for key in PRICE_COLUMNS:
        value = bar.get(key)
        if not _is_number(value):
            problems.append(f"{key}_not_finite_number")
        elif value <= 0:
            problems.append(f"{key}_not_positive")
    volume = bar.get("volume")
    if not _is_number(volume):
        problems.append("volume_not_finite_number")
    else:
        if volume < 0:
            problems.append("volume_negative")
        if float(volume) != int(volume):
            problems.append("volume_fractional")
    if not any(p.startswith(("open", "high", "low", "close")) for p in problems):
        o, h, low, c = (bar[k] for k in PRICE_COLUMNS)
        if low > h:
            problems.append("low_above_high")
        if not low <= o <= h:
            problems.append("open_outside_low_high")
        if not low <= c <= h:
            problems.append("close_outside_low_high")
    return problems


@dataclass
class ValidationReport:
    n_received: int = 0
    n_valid: int = 0
    invalid: list[dict] = field(default_factory=list)       
    duplicate_dates: list[str] = field(default_factory=list)
    was_unsorted: bool = False
    valid: pd.DataFrame = field(default_factory=pd.DataFrame)

    @property
    def n_invalid(self) -> int:
        return len(self.invalid)

    def is_date_valid(self, date: str | None) -> bool:
        return date is not None and not self.valid.empty and date in set(self.valid["date"])

    def summary(self) -> dict:
        return {
            "n_received": self.n_received,
            "n_valid": self.n_valid,
            "n_invalid": self.n_invalid,
            "invalid": self.invalid[:50],
            "duplicate_dates": self.duplicate_dates[:50],
            "was_unsorted": self.was_unsorted,
        }


def validate_bars(bars: list) -> ValidationReport:
    """Validate a snapshot. Duplicated dates with conflicting values are all rejected;
    exact duplicates are collapsed to one row (the observation is unambiguous)."""
    report = ValidationReport(n_received=len(bars) if isinstance(bars, list) else 0)
    if not isinstance(bars, list):
        report.invalid.append({"date": None, "reasons": ["bars_not_a_list"]})
        report.valid = pd.DataFrame(columns=REQUIRED_COLUMNS)
        return report

    dates = [b.get("date") if isinstance(b, dict) else None for b in bars]
    str_dates = [d for d in dates if isinstance(d, str)]
    report.was_unsorted = str_dates != sorted(str_dates)

    good: dict[str, dict] = {}
    conflicted: set[str] = set()
    for bar in bars:
        problems = check_bar(bar)
        date = bar.get("date") if isinstance(bar, dict) else None
        if problems:
            report.invalid.append({"date": date, "reasons": problems})
            continue
        clean = {k: bar[k] for k in REQUIRED_COLUMNS}
        clean["volume"] = int(clean["volume"])
        for k in PRICE_COLUMNS:
            clean[k] = float(clean[k])
        if date in good:
            if date not in report.duplicate_dates:
                report.duplicate_dates.append(date)
            if good[date] != clean:
                conflicted.add(date)
            continue
        good[date] = clean
    invalid_dates = {i["date"] for i in report.invalid if isinstance(i["date"], str)}
    for date in sorted(conflicted | (invalid_dates & set(good))):
        good.pop(date, None)
        report.invalid.append({"date": date, "reasons": ["duplicate_date_conflict"]})

    valid = pd.DataFrame(sorted(good.values(), key=lambda b: b["date"]), columns=REQUIRED_COLUMNS)
    report.valid = valid.reset_index(drop=True)
    report.n_valid = len(valid)
    return report


def canonical_sha256(bars: list) -> str | None:
    """Contract reference: sort by date (stable), json.dumps(sort_keys, compact, no NaN)."""
    try:
        ordered = sorted(bars, key=lambda b: str(b.get("date")) if isinstance(b, dict) else "")
        text = json.dumps(ordered, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                          allow_nan=False)
    except (TypeError, ValueError):
        return None
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def merge_history(stored: pd.DataFrame, snapshot_valid: pd.DataFrame, snapshot_dates: list) -> pd.DataFrame:
    """Snapshot is authoritative for the date range it covers; older stored rows are kept."""
    str_dates = sorted(d for d in snapshot_dates if isinstance(d, str))
    if not str_dates:
        return stored.copy()
    first = str_dates[0]
    older = stored[stored["date"] < first] if not stored.empty else stored
    parts = [part for part in (older, snapshot_valid) if not part.empty]
    if not parts:
        return pd.DataFrame(columns=REQUIRED_COLUMNS)
    merged = pd.concat(parts, ignore_index=True)
    merged = merged.drop_duplicates(subset="date", keep="last").sort_values("date")
    return merged.reset_index(drop=True)[REQUIRED_COLUMNS]
