from __future__ import annotations
import argparse
import json
from .data import REQUIRED_COLUMNS, df_to_bars, file_sha256, load_csv, validate_bars

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--symbol", default="NVDA")
    parser.add_argument("--until", help="keep rows with date <= UNTIL (initial snapshot)")
    args = parser.parse_args()

    df = load_csv(args.source, args.symbol)
    df = df.sort_values("date", kind="stable")
    if args.until:
        df = df[df["date"] <= args.until]
    df[REQUIRED_COLUMNS].to_csv(args.out, index=False)
    report = validate_bars(df_to_bars(df))
    print(json.dumps({"out": args.out, "rows": len(df), "first": df["date"].iloc[0], "last": df["date"].iloc[-1],
                      "sha256": file_sha256(args.out), "validation": report.summary()}, indent=2))


if __name__ == "__main__":
    main()
