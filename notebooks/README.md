# Preprocess, train, evaluate

From repository root:

```bash
pip install -r notebooks/requirements-ml.txt
```

**Preprocess**

```bash
python scripts/preprocess_training_dataset.py
python scripts/add_lag_features.py
python scripts/add_rolling_features.py
```

**Train and evaluate** (writes `metrics_*.json` and model artifacts under `--output-dir`)

```bash
python scripts/split_train_val_test.py \
  --input-csv data/training_dataset_with_lags_rolling.csv \
  --out-dir data/splits
python scripts/train_models.py --model rf \
  --train-csv data/splits/train.csv \
  --val-csv data/splits/val.csv \
  --test-csv data/splits/test.csv \
  --output-dir artifacts/models
python scripts/train_models.py --model xgb \
  --train-csv data/splits/train.csv \
  --val-csv data/splits/val.csv \
  --test-csv data/splits/test.csv \
  --output-dir artifacts/models
```
