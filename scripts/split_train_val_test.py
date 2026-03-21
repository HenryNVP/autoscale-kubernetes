#!/usr/bin/env python3
"""
Split one feature CSV into train / validation / test (default 70% / 15% / 15%).

  python scripts/split_train_val_test.py \\
    --input-csv data/training_dataset_with_lags_rolling.csv \\
    --out-dir data/splits

Writes train.csv, val.csv, test.csv and split_manifest.json under --out-dir.

By default, **lag features are restricted** to steps **1, 2, 3, 6, 12** only (matches
`foo_lag1`, `foo_lag12`, `foo_lag1_roll60s_mean`, etc.). Base columns, `timestamp`,
target, and columns without `_lag` are kept. Use `--no-lag-filter` to keep all columns.

Use --chronological to split by sorted timestamp (recommended for time-series).
Default is shuffled split with --random-state for reproducibility.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import FrozenSet, List, Optional, Sequence, Tuple

import pandas as pd

# Matches _lag1, _lag12, _lag5s (offset-style), including inside names like requests_lag1_roll60s_mean
_LAG_STEP_RE = re.compile(r"_lag(\d+)s?(?=[_.]|$)")


def _repo_root_from_here() -> Path:
    return Path(__file__).resolve().parent.parent


def filter_lag_columns(
    df: pd.DataFrame,
    *,
    allowed_steps: FrozenSet[int],
    timestamp_col: str,
    target_col: str,
) -> Tuple[pd.DataFrame, List[str]]:
    """
    Drop columns that reference a lag step not in allowed_steps.
    Always keeps timestamp_col and target_col if present.
    """
    keep_cols: List[str] = []
    dropped: List[str] = []
    for col in df.columns:
        if col == timestamp_col or col == target_col:
            keep_cols.append(col)
            continue
        bad = False
        for m in _LAG_STEP_RE.finditer(col):
            step = int(m.group(1))
            if step not in allowed_steps:
                bad = True
                break
        if bad:
            dropped.append(col)
        else:
            keep_cols.append(col)
    return df[keep_cols].copy(), dropped


def split_dataframe(
    df: pd.DataFrame,
    train_frac: float,
    val_frac: float,
    test_frac: float,
    random_state: int,
    chronological: bool,
    timestamp_col: str,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    total = train_frac + val_frac + test_frac
    if abs(total - 1.0) > 1e-6:
        raise ValueError(f"Fractions must sum to 1.0, got {total}")

    n = len(df)
    if n < 3:
        raise ValueError(f"Need at least 3 rows to split, got {n}")

    if chronological:
        if timestamp_col not in df.columns:
            raise ValueError(f"--chronological requires column {timestamp_col!r}")
        work = df.sort_values(timestamp_col).reset_index(drop=True)
    else:
        work = df.sample(frac=1.0, random_state=random_state).reset_index(drop=True)

    n_train = int(n * train_frac)
    n_val = int(n * val_frac)
    n_test = n - n_train - n_val
    # Ensure non-empty val/test when possible (integer rounding can yield 0)
    if n >= 3:
        if n_val < 1:
            n_train = max(1, n_train - 1)
            n_val += 1
            n_test = n - n_train - n_val
        if n_test < 1:
            n_train = max(1, n_train - 1)
            n_test = n - n_train - n_val
    if n_test < 1:
        raise ValueError("Split produced empty test set; increase data or adjust fractions.")

    train = work.iloc[:n_train].copy()
    val = work.iloc[n_train : n_train + n_val].copy()
    test = work.iloc[n_train + n_val :].copy()
    return train, val, test


def main(argv: Optional[Sequence[str]] = None) -> None:
    p = argparse.ArgumentParser(description="Split CSV into 70/15/15 train/val/test.")
    p.add_argument(
        "--input-csv",
        type=Path,
        default=_repo_root_from_here() / "data" / "training_dataset_with_lags_rolling.csv",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=_repo_root_from_here() / "data" / "splits",
        help="Directory for train.csv, val.csv, test.csv, split_manifest.json",
    )
    p.add_argument("--train-frac", type=float, default=0.7)
    p.add_argument("--val-frac", type=float, default=0.15)
    p.add_argument("--test-frac", type=float, default=0.15)
    p.add_argument("--random-state", type=int, default=42)
    p.add_argument(
        "--chronological",
        action="store_true",
        help="Sort by timestamp then split in order (no shuffle).",
    )
    p.add_argument("--timestamp-col", type=str, default="timestamp")
    p.add_argument(
        "--target-col",
        type=str,
        default="replicas",
        help="Target column always kept when filtering lags (default replicas).",
    )
    p.add_argument(
        "--lag-steps",
        type=str,
        default="1,2,3,6,12",
        help="Comma-separated lag steps to keep when filtering (default 1,2,3,6,12).",
    )
    p.add_argument(
        "--no-lag-filter",
        action="store_true",
        help="Keep all columns; do not drop extra lag features.",
    )
    args = p.parse_args(argv)

    inp = Path(args.input_csv).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    if not inp.exists():
        print(f"ERROR: input not found: {inp}", file=sys.stderr)
        raise SystemExit(1)

    df = pd.read_csv(inp)
    n_cols_in = len(df.columns)
    lag_filter_meta: dict = {"enabled": not args.no_lag_filter}
    dropped_cols: List[str] = []

    if not args.no_lag_filter:
        steps = frozenset(
            int(x.strip())
            for x in args.lag_steps.split(",")
            if x.strip()
        )
        if not steps:
            print("ERROR: --lag-steps produced empty set", file=sys.stderr)
            raise SystemExit(1)
        df, dropped_cols = filter_lag_columns(
            df,
            allowed_steps=steps,
            timestamp_col=args.timestamp_col,
            target_col=args.target_col,
        )
        lag_filter_meta["allowed_lag_steps"] = sorted(steps)
        lag_filter_meta["columns_dropped"] = len(dropped_cols)
        lag_filter_meta["dropped_column_names"] = dropped_cols
    n_cols_out = len(df.columns)

    train, val, test = split_dataframe(
        df,
        train_frac=args.train_frac,
        val_frac=args.val_frac,
        test_frac=args.test_frac,
        random_state=args.random_state,
        chronological=args.chronological,
        timestamp_col=args.timestamp_col,
    )

    paths = {
        "train": out_dir / "train.csv",
        "val": out_dir / "val.csv",
        "test": out_dir / "test.csv",
    }
    train.to_csv(paths["train"], index=False)
    val.to_csv(paths["val"], index=False)
    test.to_csv(paths["test"], index=False)

    manifest = {
        "input_csv": str(inp),
        "out_dir": str(out_dir),
        "chronological": args.chronological,
        "random_state": args.random_state,
        "fractions": {
            "train": args.train_frac,
            "val": args.val_frac,
            "test": args.test_frac,
        },
        "counts": {
            "train": len(train),
            "val": len(val),
            "test": len(test),
            "total": len(df),
        },
        "columns_input": n_cols_in,
        "columns_after_lag_filter": n_cols_out,
        "lag_filter": lag_filter_meta,
        "files": {k: str(v) for k, v in paths.items()},
    }
    man_path = out_dir / "split_manifest.json"
    with man_path.open("w") as f:
        json.dump(manifest, f, indent=2)

    print(json.dumps(manifest, indent=2))
    print(f"\nWrote {paths['train']}, {paths['val']}, {paths['test']}, {man_path}")


if __name__ == "__main__":
    main()
