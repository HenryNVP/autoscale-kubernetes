#!/usr/bin/env python3
"""
Split one feature CSV into train / validation / test.

Defaults (edit constants below): 70/15/15, shuffle seed 42, lag steps {1,2,3,6,12} only.

  python scripts/split_train_val_test.py
  python scripts/split_train_val_test.py --input-csv path/to/features.csv --out-dir data/splits
  python scripts/split_train_val_test.py --chronological
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import FrozenSet, List, Optional, Sequence, Tuple

import pandas as pd

# --- defaults (edit here) ---
TRAIN_FRAC = 0.7
VAL_FRAC = 0.15
TEST_FRAC = 0.15
RANDOM_STATE = 42
TIMESTAMP_COL = "timestamp"
TARGET_COL = "replicas"
ALLOWED_LAG_STEPS: FrozenSet[int] = frozenset({1, 2, 3, 6, 12})
LAG_FILTER_ENABLED = True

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
    keep_cols: List[str] = []
    dropped: List[str] = []
    for col in df.columns:
        if col == timestamp_col or col == target_col:
            keep_cols.append(col)
            continue
        bad = False
        for m in _LAG_STEP_RE.finditer(col):
            if int(m.group(1)) not in allowed_steps:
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
    root = _repo_root_from_here()
    p = argparse.ArgumentParser(description="Split CSV into train/val/test (defaults in script).")
    p.add_argument(
        "--input-csv",
        type=Path,
        default=root / "data" / "training_dataset_with_lags_rolling.csv",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=root / "data" / "splits",
    )
    p.add_argument(
        "--chronological",
        action="store_true",
        help="Sort by timestamp then split in order (no shuffle).",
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
    lag_filter_meta: dict = {"enabled": LAG_FILTER_ENABLED}
    dropped_cols: List[str] = []

    if LAG_FILTER_ENABLED:
        df, dropped_cols = filter_lag_columns(
            df,
            allowed_steps=ALLOWED_LAG_STEPS,
            timestamp_col=TIMESTAMP_COL,
            target_col=TARGET_COL,
        )
        lag_filter_meta["allowed_lag_steps"] = sorted(ALLOWED_LAG_STEPS)
        lag_filter_meta["columns_dropped"] = len(dropped_cols)
        lag_filter_meta["dropped_column_names"] = dropped_cols
    n_cols_out = len(df.columns)

    train, val, test = split_dataframe(
        df,
        train_frac=TRAIN_FRAC,
        val_frac=VAL_FRAC,
        test_frac=TEST_FRAC,
        random_state=RANDOM_STATE,
        chronological=args.chronological,
        timestamp_col=TIMESTAMP_COL,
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
        "random_state": RANDOM_STATE,
        "fractions": {"train": TRAIN_FRAC, "val": VAL_FRAC, "test": TEST_FRAC},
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
