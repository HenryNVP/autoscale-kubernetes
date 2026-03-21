#!/usr/bin/env python3
"""
Add lag features to a time-sorted training CSV (e.g. output of preprocess_training_dataset.py).

Two modes (see --mode):

1) index — For each row i and lag k in 1..max_lags, copy the value from row i-k
   only if (timestamp[i] - timestamp[i-k]) <= window_seconds. Otherwise the cell is empty.

2) offset — For each lag offset in seconds (default 5,10,...,60), find the last row with
   timestamp <= (current_timestamp - offset) (as-of / backward) and copy values from that row.
   If no such row exists, the cell is empty.

Empty cells are written as blank fields (CSV); downstream you can impute or drop.

Typical use with 5s bucketed data and a 60s window: --mode index --max-lags 12
"""

from __future__ import annotations

import argparse
import bisect
import csv
from pathlib import Path
from typing import Dict, List, Sequence, Tuple


def parse_float(s: str) -> float:
    s = (s or "").strip()
    if not s:
        raise ValueError("empty")
    return float(s)


def load_rows(path: Path) -> Tuple[List[str], List[Dict[str, str]]]:
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise SystemExit(f"No header in {path}")
        fieldnames = list(reader.fieldnames)
        rows = [dict(r) for r in reader]
    return fieldnames, rows


def sort_by_timestamp(rows: List[Dict[str, str]], ts_key: str = "timestamp") -> None:
    def key(r: Dict[str, str]) -> int:
        return int(float(r[ts_key]))

    rows.sort(key=key)


def pick_feature_columns(
    fieldnames: Sequence[str],
    ts_key: str,
    include: str | None,
    exclude: str | None,
) -> List[str]:
    if include:
        cols = [c.strip() for c in include.split(",") if c.strip()]
        for c in cols:
            if c not in fieldnames:
                raise SystemExit(f"Unknown column in --features: {c}")
        return cols

    skip = {ts_key}
    if exclude:
        for c in exclude.split(","):
            c = c.strip()
            if c:
                skip.add(c)
    return [c for c in fieldnames if c not in skip]


def add_index_lags(
    rows: List[Dict[str, str]],
    feature_cols: Sequence[str],
    ts_key: str,
    window_seconds: int,
    max_lags: int,
) -> Tuple[List[str], List[Dict[str, str]]]:
    times = [int(float(r[ts_key])) for r in rows]
    lag_names: List[str] = []
    for col in feature_cols:
        for k in range(1, max_lags + 1):
            lag_names.append(f"{col}_lag{k}")

    out_rows: List[Dict[str, str]] = []
    for i, row in enumerate(rows):
        new = dict(row)
        t = times[i]
        for col in feature_cols:
            for k in range(1, max_lags + 1):
                name = f"{col}_lag{k}"
                if i - k < 0:
                    new[name] = ""
                    continue
                if t - times[i - k] > window_seconds:
                    new[name] = ""
                    continue
                new[name] = rows[i - k].get(col, "")
        out_rows.append(new)

    return lag_names, out_rows


def add_offset_lags(
    rows: List[Dict[str, str]],
    feature_cols: Sequence[str],
    ts_key: str,
    offsets_seconds: Sequence[int],
) -> Tuple[List[str], List[Dict[str, str]]]:
    times = [int(float(r[ts_key])) for r in rows]
    lag_names: List[str] = []
    for col in feature_cols:
        for off in offsets_seconds:
            lag_names.append(f"{col}_lag{off}s")

    out_rows: List[Dict[str, str]] = []
    for i, row in enumerate(rows):
        new = dict(row)
        t = times[i]
        for col in feature_cols:
            for off in offsets_seconds:
                name = f"{col}_lag{off}s"
                target = t - off
                j = bisect.bisect_right(times, target) - 1
                if j < 0:
                    new[name] = ""
                else:
                    new[name] = rows[j].get(col, "")
        out_rows.append(new)

    return lag_names, out_rows


def write_csv(path: Path, fieldnames: List[str], rows: List[Dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def main() -> None:
    p = argparse.ArgumentParser(description="Add lag features within a time window.")
    p.add_argument("--input-csv", type=Path, default=Path("data/training_dataset.csv"))
    p.add_argument("--output-csv", type=Path, default=Path("data/training_dataset_with_lags.csv"))
    p.add_argument("--timestamp-col", type=str, default="timestamp")
    p.add_argument(
        "--mode",
        choices=("index", "offset"),
        default="index",
        help="index: k-th previous row if within window; offset: as-of lookup at t-offset",
    )
    p.add_argument(
        "--window-seconds",
        type=int,
        default=60,
        help="Max age of lagged row for mode=index (seconds).",
    )
    p.add_argument(
        "--max-lags",
        type=int,
        default=12,
        help="Number of step lags for mode=index (e.g. 12 steps × ~5s ≈ 60s).",
    )
    p.add_argument(
        "--offsets-seconds",
        type=str,
        default="5,10,15,20,25,30,35,40,45,50,55,60",
        help="Comma-separated offsets for mode=offset.",
    )
    p.add_argument(
        "--features",
        type=str,
        default=None,
        help="Comma-separated columns to lag; default: all except timestamp.",
    )
    p.add_argument(
        "--exclude",
        type=str,
        default=None,
        help="Comma-separated columns to skip when --features is not set (e.g. replicas).",
    )
    args = p.parse_args()

    fieldnames, rows = load_rows(args.input_csv)
    if args.timestamp_col not in fieldnames:
        raise SystemExit(f"Missing timestamp column {args.timestamp_col!r} in {args.input_csv}")

    sort_by_timestamp(rows, ts_key=args.timestamp_col)

    feature_cols = pick_feature_columns(
        fieldnames,
        ts_key=args.timestamp_col,
        include=args.features,
        exclude=args.exclude,
    )
    if not feature_cols:
        raise SystemExit("No feature columns to lag.")

    if args.mode == "index":
        lag_names, out_rows = add_index_lags(
            rows,
            feature_cols,
            ts_key=args.timestamp_col,
            window_seconds=args.window_seconds,
            max_lags=args.max_lags,
        )
    else:
        offsets = [int(x.strip()) for x in args.offsets_seconds.split(",") if x.strip()]
        if not offsets:
            raise SystemExit("No offsets in --offsets-seconds")
        lag_names, out_rows = add_offset_lags(
            rows,
            feature_cols,
            ts_key=args.timestamp_col,
            offsets_seconds=offsets,
        )

    out_fields = list(fieldnames) + lag_names
    write_csv(args.output_csv, out_fields, out_rows)

    print(f"[lag] Read {len(rows)} rows from {args.input_csv}")
    print(f"[lag] Mode={args.mode} features={len(feature_cols)} lag_columns={len(lag_names)}")
    print(f"[lag] Wrote {args.output_csv}")


if __name__ == "__main__":
    main()
