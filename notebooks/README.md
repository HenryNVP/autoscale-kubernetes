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
