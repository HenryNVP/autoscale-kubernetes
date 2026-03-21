#!/usr/bin/env python3
"""
Add rolling (sliding-window) statistics to a time-sorted CSV.

Designed for outputs like preprocess_training_dataset.py (timestamp + numeric features).

Window types (use exactly one):
  --window-seconds N   Include all rows with (timestamp[i] - timestamp[j]) <= N
                       and j <= i (past + current, causal).

  --window-rows K      Include the last K rows ending at i (row-based; ignores clock gaps).

For each selected feature column, appends columns:
  {col}_roll{label}_mean, _std, _min, _max, _sum, _count
where {label} is like "60s" or "12r" depending on window mode.

Empty / non-numeric cells are skipped inside the window when computing stats (count reflects
only parsed values). If count < --min-periods, rolled stats are blank.

Example:
  python3 scripts/add_rolling_features.py \\
    --input-csv data/training_dataset.csv \\
    --output-csv data/training_dataset_with_rolling.csv \\
    --window-seconds 60 \\
    --stats mean,std,min,max
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple


def load_rows(path: Path) -> Tuple[List[str], List[Dict[str, str]]]:
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise SystemExit(f"No header in {path}")
        fieldnames = list(reader.fieldnames)
        rows = [dict(r) for r in reader]
    return fieldnames, rows


def sort_by_timestamp(rows: List[Dict[str, str]], ts_key: str = "timestamp") -> None:
    rows.sort(key=lambda r: int(float(r[ts_key])))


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


def parse_float_loose(s: str) -> Optional[float]:
    s = (s or "").strip()
    if not s:
        return None
    try:
        return float(s)
    except ValueError:
        return None


def compute_stats(values: List[float], want: Sequence[str]) -> Dict[str, Optional[float]]:
    n = len(values)
    out: Dict[str, Optional[float]] = {}
    if n == 0:
        for w in want:
            out[w] = None
        return out

    if "sum" in want or "mean" in want or "std" in want:
        total = math.fsum(values)

    if "mean" in want:
        out["mean"] = total / n
    if "sum" in want:
        out["sum"] = total
    if "min" in want:
        out["min"] = min(values)
    if "max" in want:
        out["max"] = max(values)
    if "count" in want:
        out["count"] = float(n)

    if "std" in want:
        if n < 2:
            out["std"] = None
        else:
            mean = total / n
            var = math.fsum((x - mean) ** 2 for x in values) / (n - 1)
            out["std"] = math.sqrt(var)

    return out


def fmt_val(x: Optional[float]) -> str:
    if x is None:
        return ""
    return repr(x) if isinstance(x, float) and (math.isnan(x) or math.isinf(x)) else str(x)


def window_indices_time(
    times: Sequence[int], i: int, window_seconds: int, left_ptr: List[int]
) -> Tuple[int, int]:
    """Advance left_ptr[0] so all j in [left, i] satisfy times[i]-times[j] <= window_seconds."""
    t = times[i]
    left = left_ptr[0]
    while left < i and t - times[left] > window_seconds:
        left += 1
    left_ptr[0] = left
    return left, i + 1


def window_indices_rows(i: int, window_rows: int) -> Tuple[int, int]:
    lo = max(0, i - window_rows + 1)
    return lo, i + 1


def add_rolling_features(
    rows: List[Dict[str, str]],
    feature_cols: Sequence[str],
    ts_key: str,
    window_seconds: Optional[int],
    window_rows: Optional[int],
    stats: Sequence[str],
    min_periods: int,
) -> Tuple[List[str], List[Dict[str, str]]]:
    times = [int(float(r[ts_key])) for r in rows]
    n = len(rows)

    if window_seconds is not None:
        label = f"{window_seconds}s"
        left_ptr = [0]

        def bounds(i: int) -> Tuple[int, int]:
            return window_indices_time(times, i, window_seconds, left_ptr)
    elif window_rows is not None:
        label = f"{window_rows}r"

        def bounds(i: int) -> Tuple[int, int]:
            return window_indices_rows(i, window_rows)
    else:
        raise AssertionError("window not set")

    new_names: List[str] = []
    for col in feature_cols:
        for st in stats:
            new_names.append(f"{col}_roll{label}_{st}")

    out_rows: List[Dict[str, str]] = []
    for i in range(n):
        lo, hi = bounds(i)
        new = dict(rows[i])
        for col in feature_cols:
            vals: List[float] = []
            for j in range(lo, hi):
                v = parse_float_loose(rows[j].get(col, ""))
                if v is not None:
                    vals.append(v)
            computed = compute_stats(vals, stats)
            if len(vals) < min_periods:
                for st in stats:
                    new[f"{col}_roll{label}_{st}"] = ""
            else:
                for st in stats:
                    new[f"{col}_roll{label}_{st}"] = fmt_val(computed.get(st))
        out_rows.append(new)

    return new_names, out_rows


def write_csv(path: Path, fieldnames: List[str], rows: List[Dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def main() -> None:
    p = argparse.ArgumentParser(description="Add rolling window features to a CSV.")
    p.add_argument("--input-csv", type=Path, default=Path("data/training_dataset.csv"))
    p.add_argument("--output-csv", type=Path, default=Path("data/training_dataset_with_rolling.csv"))
    p.add_argument("--timestamp-col", type=str, default="timestamp")
    p.add_argument(
        "--window-seconds",
        type=int,
        default=None,
        help="Causal time window: include rows at most this many seconds before current row.",
    )
    p.add_argument(
        "--window-rows",
        type=int,
        default=None,
        help="Include the last K rows (including current). Mutually exclusive with --window-seconds.",
    )
    p.add_argument(
        "--stats",
        type=str,
        default="mean,std,min,max,sum,count",
        help="Comma-separated: mean,std,min,max,sum,count",
    )
    p.add_argument(
        "--min-periods",
        type=int,
        default=1,
        help="Minimum parsed values in window required to emit stats.",
    )
    p.add_argument(
        "--features",
        type=str,
        default=None,
        help="Comma-separated columns to roll; default: all except timestamp.",
    )
    p.add_argument(
        "--exclude",
        type=str,
        default=None,
        help="Comma-separated columns to skip when --features is not set.",
    )
    args = p.parse_args()

    ws, wr = args.window_seconds, args.window_rows
    if ws is None and wr is None:
        ws = 60
    if ws is not None and wr is not None:
        raise SystemExit("Use only one of --window-seconds or --window-rows")

    stats = [s.strip() for s in args.stats.split(",") if s.strip()]
    allowed = {"mean", "std", "min", "max", "sum", "count"}
    for s in stats:
        if s not in allowed:
            raise SystemExit(f"Unknown stat {s!r}; allowed: {sorted(allowed)}")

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
        raise SystemExit("No feature columns to roll.")

    new_names, out_rows = add_rolling_features(
        rows,
        feature_cols,
        ts_key=args.timestamp_col,
        window_seconds=ws,
        window_rows=wr,
        stats=stats,
        min_periods=args.min_periods,
    )

    out_fields = list(fieldnames) + new_names
    write_csv(args.output_csv, out_fields, out_rows)

    win_desc = f"{ws}s" if ws is not None else f"{wr} rows"
    print(f"[rolling] Read {len(rows)} rows from {args.input_csv}")
    print(f"[rolling] Window={win_desc} features={len(feature_cols)} stats={stats}")
    print(f"[rolling] Added {len(new_names)} columns -> {args.output_csv}")


if __name__ == "__main__":
    main()
