# AGENTS.md

Learning journal for gradient boosting (XGBoost / LightGBM): theory notes in `docs/`, experiment notebooks in `notebooks/`. This is a **pure notebook project** — there is no `src/` package and no CLI. Each notebook is self-contained (tool functions + plotly plotting inlined) and can be Run All independently. Handoff context: `docs/about.md` (Chinese; it references a `HANDOFF.md` that does not exist).

## Environment & commands

- Python 3.14 managed by `uv` + `pyproject.toml`. Never `pip install`; add deps with `uv add <pkg>` (dev deps: `uv add --group dev <pkg>`). Run everything via `uv run <cmd>`.
- `[tool.uv] package = false` — no buildable package, notebooks only.
- macOS needs `brew install libomp` before XGBoost/LightGBM can import.
- No pytest, lint, or typecheck configured. After editing a notebook, run:
  ```bash
  uv run python -c "import json,glob;[json.load(open(f)) for f in glob.glob('notebooks/**/*.ipynb',recursive=True)];print('OK')"
  ```
- Smoke check for a notebook: `uv run jupyter nbconvert --to notebook --execute notebooks/<path>.ipynb --output /tmp/out.ipynb`

## Layout & conventions

- Run notebooks from the repo root so `ROOT` detection (`notebooks/` marker) resolves `datasets/`.
- `notebooks/wafer_yield/` contains the real, completed research reports:
  - `00_download_wafer_data.ipynb` (download + SHA256 verification)
  - `01_feature_analysis.ipynb`, `02_xgboost.ipynb`, `03_lightgbm.ipynb`
- Each wafer_yield notebook inlines its needed feature/eval/plot helpers in a "工具函数" block (replacements for the former `src/wafer_features.py` / `wafer_eval.py` / `wafer_plot.py`). Plotting is Plotly; SHAP figures still use matplotlib.
- `notebooks/xgboost/` and `notebooks/lightgbm/` are templates, not real outputs: `DATA_PATH`/`TARGET_COLUMN`/`CATEGORICAL_COLUMNS` are placeholders marked `# <-- 需要修改`; fill them per `datasets/README.md` (use `insurance.csv`, target `charges`).

## Data & git rules

- `datasets/` tracks the real datasets (currently `insurance.csv` and `wafer_probe/`), each registered in `datasets/README.md` (description, license, source). `models/` (except `.gitkeep`) stays gitignored — trained models are never committed.
- Fetch wafer data by running `notebooks/wafer_yield/00_download_wafer_data.ipynb` (downloads into `datasets/wafer_probe/` + SHA256 check).
- Docs, notebook markdown cells, and code comments are written in Chinese; identifiers, library names, and path placeholders stay in English.
- `README.md` badges still contain a `your-github-username` placeholder to replace before release.