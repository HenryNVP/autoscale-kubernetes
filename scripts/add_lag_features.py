#!/usr/bin/env python3
"""
Add lag features to a time-sorted training CSV (e.g. output of preprocess_training_dataset.py).

Uses **index lags** only: row i-k within WINDOW_SECONDS (see constants below).
Empty cells are blank in the CSV.

CLI: --input-csv, --output-csv only; lag window/size are constants in this file.
"""

from __future__ import annotations

import argparse
import bisect
import csv
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

# --- defaults (edit here) ---
def _root() -> Path:
    return Path(__file__).resolve().parent.parent


DEFAULT_INPUT_CSV = _root() / "data" / "training_dataset.csv"
DEFAULT_OUTPUT_CSV = _root() / "data" / "training_dataset_with_lags.csv"
TIMESTAMP_COL = "timestamp"
WINDOW_SECONDS = 60
MAX_LAGS = 12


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
    p = argparse.ArgumentParser(description="Add lag features (defaults in script).")
    p.add_argument("--input-csv", type=Path, default=DEFAULT_INPUT_CSV)
    p.add_argument("--output-csv", type=Path, default=DEFAULT_OUTPUT_CSV)
    args = p.parse_args()

    fieldnames, rows = load_rows(args.input_csv)
    if TIMESTAMP_COL not in fieldnames:
        raise SystemExit(f"Missing timestamp column {TIMESTAMP_COL!r} in {args.input_csv}")

    sort_by_timestamp(rows, ts_key=TIMESTAMP_COL)

    feature_cols = pick_feature_columns(
        fieldnames,
        ts_key=TIMESTAMP_COL,
        include=None,
        exclude=None,
    )
    if not feature_cols:
        raise SystemExit("No feature columns to lag.")

    lag_names, out_rows = add_index_lags(
        rows,
        feature_cols,
        ts_key=TIMESTAMP_COL,
        window_seconds=WINDOW_SECONDS,
        max_lags=MAX_LAGS,
    )

    out_fields = list(fieldnames) + lag_names
    write_csv(args.output_csv, out_fields, out_rows)

    print(f"[lag] Read {len(rows)} rows from {args.input_csv}")
    print(
        f"[lag] index lags window={WINDOW_SECONDS}s max_lags={MAX_LAGS} "
        f"features={len(feature_cols)} lag_columns={len(lag_names)}"
    )
    print(f"[lag] Wrote {args.output_csv}")


if __name__ == "__main__":
    main()
