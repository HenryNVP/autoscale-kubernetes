# Notebooks

## Run `training_eda.ipynb`

Install dependencies (includes the **classic Notebook** app, not just Jupyter core):

```bash
pip install -r notebooks/requirements.txt
```

Then either:

```bash
cd ~/Projects/autoscale-kubernetes
jupyter notebook notebooks/training_eda.ipynb
```

Or, if the `jupyter` shim still doesn’t see `notebook`:

```bash
python3 -m notebook notebooks/training_eda.ipynb
```

### Alternative: JupyterLab

```bash
pip install jupyterlab
cd ~/Projects/autoscale-kubernetes
jupyter lab notebooks/training_eda.ipynb
```

### VS Code / Cursor

Open `notebooks/training_eda.ipynb` in the editor and pick a Python interpreter that has `pandas`, `matplotlib`, and `seaborn` installed—no `jupyter notebook` CLI required.

---

## Data prep (optional CLI)

From repo root, paths default to `data/…` (edit constants in each script to change bucket, lags, rolling window, etc.):

```bash
python scripts/preprocess_training_dataset.py
python scripts/add_lag_features.py
python scripts/add_rolling_features.py
```

Each accepts only `--input-dir` / `--input-csv` and `--output-csv` overrides.

---

## Train models (`train_models.ipynb` + CLI)

Install ML deps:

```bash
pip install -r notebooks/requirements-ml.txt
```

**1 — Split** (70% / 15% / 15% → `data/splits/`):

```bash
python scripts/split_train_val_test.py \
  --input-csv data/training_dataset_with_lags_rolling.csv \
  --out-dir data/splits
```

By default the split script **keeps only lag steps 1, 2, 3, 6, 12** (plus non-lag columns like base features and rolling stats). To change fractions, seed, or lag filtering, edit constants at the top of `scripts/split_train_val_test.py`.

Optional: `--chronological` to split in timestamp order.

**2 — Train** (reads `train.csv`, `val.csv`, `test.csv`):

```bash
python scripts/train_models.py --model rf \
  --train-csv data/splits/train.csv \
  --val-csv data/splits/val.csv \
  --test-csv data/splits/test.csv \
  --output-dir artifacts/models
```

(`--model rf` is the default if omitted.)

**One model per run:** `--model rf` or `--model xgb` (aliases `random_forest`, `xgboost`). Run the command twice to train both.

**Device (XGBoost only):** `--device cpu` (default) | `gpu` | `cuda`. Random Forest ignores `--device`.

```bash
python scripts/train_models.py --model xgb --device cuda \
  --train-csv data/splits/train.csv --val-csv data/splits/val.csv \
  --test-csv data/splits/test.csv --output-dir artifacts/models
```

See [XGBoost GPU support](https://xgboost.readthedocs.io/en/stable/gpu/index.html).

**Notebook:** `notebooks/train_models.ipynb` runs split then train via subprocess.

Outputs: **`metrics_rf.json`** or **`metrics_xgb.json`** (per run), plus **`metrics.json`** (combined `rf` + `xgb` when both trained). Also `random_forest.joblib` or `xgboost.joblib` and the matching feature-importance CSV.
