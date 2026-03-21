#!/usr/bin/env python3
"""
Train one model (Random Forest or XGBoost) on pre-split train/val/test CSVs.

  python scripts/split_train_val_test.py --input-csv data/your_features.csv --out-dir data/splits
  python scripts/train_models.py --train-csv data/splits/train.csv \\
      --val-csv data/splits/val.csv --test-csv data/splits/test.csv --output-dir artifacts/models
  python scripts/train_models.py --model xgb --device cuda --train-csv ...

See notebooks/train_models.ipynb to run via subprocess.

--device is only used for XGBoost (cpu | gpu | cuda). RF ignores it.

Metrics files (same --output-dir, train RF then XGBoost without overwriting):
  - metrics_rf.json, metrics_xgb.json — one per model
  - metrics.json — combined { "rf": ..., "xgb": ... } rebuilt after each run
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

try:
    import joblib
except ImportError:  # pragma: no cover
    joblib = None

try:
    import xgboost as xgb
except ImportError:  # pragma: no cover
    xgb = None  # type: ignore

# --- tweak training here (CLI only: model, paths, --device for XGBoost) ---
TARGET_COL = "replicas"
RANDOM_STATE = 42
N_ESTIMATORS_RF = 200
MAX_DEPTH_RF: Optional[int] = None
N_ESTIMATORS_XGB = 200
XGB_LEARNING_RATE = 0.05
XGB_MAX_DEPTH = 6
DEFAULT_XGB_DEVICE = "cpu"


def _repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _rebuild_combined_metrics_json(output_dir: Path) -> Path:
    """Merge metrics_rf.json + metrics_xgb.json into metrics.json if they exist."""
    output_dir = Path(output_dir)
    combined: Dict[str, Any] = {}
    for key in ("rf", "xgb"):
        p = output_dir / f"metrics_{key}.json"
        if p.exists():
            with p.open() as f:
                combined[key] = json.load(f)
    out_path = output_dir / "metrics.json"
    with out_path.open("w") as f:
        json.dump(combined, f, indent=2, default=str)
    return out_path


def _dump_model(model: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if joblib is not None:
        joblib.dump(model, path)
    else:
        with path.open("wb") as f:
            pickle.dump(model, f)


def _metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": float(r2_score(y_true, y_pred)),
    }


def _prepare(
    df: pd.DataFrame,
    target_col: str,
    feature_cols: List[str],
) -> Tuple[pd.DataFrame, pd.Series]:
    X = df[feature_cols].copy()
    for c in X.columns:
        X[c] = pd.to_numeric(X[c], errors="coerce")
    y = pd.to_numeric(df[target_col], errors="coerce")
    m = y.notna()
    return X.loc[m], y.loc[m]


def _fit_rf(
    X: pd.DataFrame,
    y: pd.Series,
    random_state: int,
    n_estimators: int,
    max_depth: Optional[int],
) -> Pipeline:
    prep = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    rf = RandomForestRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=random_state,
        n_jobs=-1,
    )
    model = Pipeline([("prep", prep), ("rf", rf)])
    model.fit(X, y)
    return model


def _xgb_major_version() -> int:
    if xgb is None:
        return 0
    return int(xgb.__version__.split(".")[0])


def _fit_xgb(
    X: pd.DataFrame,
    y: pd.Series,
    random_state: int,
    n_estimators: int,
    learning_rate: float,
    max_depth: int,
    device: str = "cpu",
) -> Pipeline:
    if xgb is None:
        raise ImportError("xgboost is not installed. Run: pip install xgboost")
    prep = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    dev = device.lower().strip()
    use_gpu = dev in ("gpu", "cuda")

    kw: Dict[str, Any] = {
        "n_estimators": n_estimators,
        "learning_rate": learning_rate,
        "max_depth": max_depth,
        "random_state": random_state,
        "verbosity": 0,
    }
    if use_gpu:
        kw["n_jobs"] = 1
        if _xgb_major_version() >= 2:
            kw["tree_method"] = "hist"
            kw["device"] = "cuda"
        else:
            kw["tree_method"] = "gpu_hist"
    else:
        kw["tree_method"] = "hist"
        kw["n_jobs"] = -1
        if _xgb_major_version() >= 2:
            kw["device"] = "cpu"

    reg = xgb.XGBRegressor(**kw)
    model = Pipeline([("prep", prep), ("xgb", reg)])
    model.fit(X, y)
    return model


def _rf_importance(model: Pipeline, names: List[str]) -> pd.DataFrame:
    rf: RandomForestRegressor = model.named_steps["rf"]
    return (
        pd.DataFrame({"feature": names, "importance": rf.feature_importances_})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )


def _xgb_importance(model: Pipeline, names: List[str]) -> pd.DataFrame:
    reg = model.named_steps["xgb"]
    return (
        pd.DataFrame({"feature": names, "importance": reg.feature_importances_})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )


def _normalize_model(name: str) -> str:
    n = name.strip().lower()
    if n in ("rf", "random_forest"):
        return "rf"
    if n in ("xgb", "xgboost"):
        return "xgb"
    raise ValueError(f"Unknown --model {name!r}; use rf or xgb")


def run_training(
    train_csv: Path,
    val_csv: Path,
    test_csv: Path,
    output_dir: Path,
    model: str,
    *,
    target_col: str = TARGET_COL,
    device: str = DEFAULT_XGB_DEVICE,
) -> Dict[str, Any]:
    m = _normalize_model(model)
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(train_csv)
    val_df = pd.read_csv(val_csv)
    test_df = pd.read_csv(test_csv)

    if target_col not in train_df.columns:
        raise ValueError(f"Missing target {target_col!r} in train CSV")

    drop = {"timestamp", target_col}
    drop = {c for c in drop if c in train_df.columns}
    feature_cols = [c for c in train_df.columns if c not in drop]

    X_train, y_train = _prepare(train_df, target_col, feature_cols)
    X_val, y_val = _prepare(val_df, target_col, feature_cols)
    X_test, y_test = _prepare(test_df, target_col, feature_cols)

    if len(X_train) < 2:
        raise ValueError("Need at least 2 training rows")

    out: Dict[str, Any] = {
        "model": m,
        "train_csv": str(Path(train_csv).resolve()),
        "val_csv": str(Path(val_csv).resolve()),
        "test_csv": str(Path(test_csv).resolve()),
        "output_dir": str(output_dir),
        "n_train": len(X_train),
        "n_val": len(X_val),
        "n_test": len(X_test),
        "target": target_col,
        "features": feature_cols,
    }

    if m == "rf":
        rf = _fit_rf(
            X_train, y_train, RANDOM_STATE, N_ESTIMATORS_RF, MAX_DEPTH_RF
        )
        out["val_metrics"] = _metrics(np.asarray(y_val), rf.predict(X_val))
        out["test_metrics"] = _metrics(np.asarray(y_test), rf.predict(X_test))
        out["model_path"] = str(output_dir / "random_forest.joblib")
        out["importance_csv"] = str(output_dir / "feature_importance_random_forest.csv")
        _dump_model(rf, Path(out["model_path"]))
        _rf_importance(rf, feature_cols).to_csv(out["importance_csv"], index=False)
    else:
        if xgb is None:
            raise ImportError("xgboost is not installed. Run: pip install xgboost")
        xgb_model = _fit_xgb(
            X_train,
            y_train,
            RANDOM_STATE,
            N_ESTIMATORS_XGB,
            XGB_LEARNING_RATE,
            XGB_MAX_DEPTH,
            device=device,
        )
        out["device"] = device
        out["val_metrics"] = _metrics(np.asarray(y_val), xgb_model.predict(X_val))
        out["test_metrics"] = _metrics(np.asarray(y_test), xgb_model.predict(X_test))
        out["model_path"] = str(output_dir / "xgboost.joblib")
        out["importance_csv"] = str(output_dir / "feature_importance_xgboost.csv")
        _dump_model(xgb_model, Path(out["model_path"]))
        _xgb_importance(xgb_model, feature_cols).to_csv(out["importance_csv"], index=False)

    per_path = output_dir / f"metrics_{m}.json"
    with per_path.open("w") as f:
        json.dump(out, f, indent=2, default=str)

    combined_path = _rebuild_combined_metrics_json(output_dir)
    out["metrics_json"] = str(per_path)
    out["metrics_json_combined"] = str(combined_path)
    return out


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    root = _repo_root()
    splits = root / "data" / "splits"
    p = argparse.ArgumentParser(
        description="Train one model (Random Forest or XGBoost) on train/val/test CSVs."
    )
    p.add_argument("--train-csv", type=Path, default=splits / "train.csv")
    p.add_argument("--val-csv", type=Path, default=splits / "val.csv")
    p.add_argument("--test-csv", type=Path, default=splits / "test.csv")
    p.add_argument("--output-dir", type=Path, default=root / "artifacts" / "models")
    p.add_argument(
        "--model",
        type=str,
        default="rf",
        choices=("rf", "xgb", "random_forest", "xgboost"),
        help="rf or xgb (aliases random_forest, xgboost). Hyperparameters: edit script constants.",
    )
    p.add_argument(
        "--device",
        type=str,
        default=DEFAULT_XGB_DEVICE,
        choices=("cpu", "gpu", "cuda"),
        help="XGBoost only. RF ignores this.",
    )
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    try:
        result = run_training(
            train_csv=args.train_csv,
            val_csv=args.val_csv,
            test_csv=args.test_csv,
            output_dir=args.output_dir,
            model=args.model,
            device=args.device,
        )
    except Exception as e:
        print(f"ERROR: {e}", file=sys.stderr)
        raise SystemExit(1) from e

    slim = {k: v for k, v in result.items() if k != "features"}
    print(json.dumps(slim, indent=2, default=str))
    print(
        f"\n{result['model'].upper()} val:",
        result["val_metrics"],
        "test:",
        result["test_metrics"],
    )


if __name__ == "__main__":
    main()
