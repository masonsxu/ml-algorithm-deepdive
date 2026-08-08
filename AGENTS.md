# AGENTS.md

Learning journal for gradient boosting (XGBoost / LightGBM): theory notes in `docs/`, experiment notebooks, and reusable modules in `src/`. Handoff context: `docs/about.md` (Chinese; it references a `HANDOFF.md` that does not exist).

## Environment & commands

- Python 3.14 managed by `uv` + `pyproject.toml`. Never `pip install`; add deps with `uv add <pkg>` (dev deps: `uv add --group dev <pkg>`). Run everything via `uv run <cmd>`.
- macOS needs `brew install libomp` before XGBoost/LightGBM can import.
- No pytest, lint, or typecheck configured. After editing Python, run:
  ```bash
  uv run python -m py_compile src/*.py src/utils/*.py
  uv run python -c "import json,glob;[json.load(open(f)) for f in glob.glob('notebooks/**/*.ipynb',recursive=True)];print('OK')"
  ```
- Smoke checks that must keep working: `uv run ml-algorithm-deepdive`, `uv run python -m src.train`.

## Layout & import conventions

- Run from the repo root. Imports are absolute: `from src.train import ...`, `from src.wafer_features import ...`. Never `import utils`.
- `src/train.py` exposes a single `train_model(library, X_train, y_train, ...)` supporting only `library in {"xgboost", "lightgbm"}`. Adding an algorithm (e.g. CatBoost) means editing `SUPPORTED_LIBRARIES` + `_build_model()` in `src/train.py:22`.
- `src/wafer_features.py` is the real feature-engineering module (spatial neighbor means, lot offsets, spec-limit pass/fail targets, GroupKFold CV) used by the wafer experiment.
- `src/ml_algorithm_deepdive/` is a placeholder package that only registers the CLI entry point; don't put real logic there.

## Notebooks

- `notebooks/xgboost/` and `notebooks/lightgbm/` are templates, not real outputs: `DATA_PATH`/`TARGET_COLUMN`/`CATEGORICAL_COLUMNS` are placeholders marked `# <-- 需要修改`; fill them per `datasets/README.md` (use `insurance.csv`, target `charges`).
- `notebooks/wafer_yield/` contains three completed, self-contained research reports (real data, executed outputs): `01_feature_analysis.ipynb` (data audit → evidence-based target selection → spatial/offset feature engineering → EDA), `02_xgboost.ipynb` (XGBoost on raw probe features, GroupKFold by Wafer, rigorous eval + prediction + SHAP), `03_lightgbm.ipynb` (LightGBM on the 297-dim `LGB_FEATS`, head-to-head attribution with an XGBoost-on-same-features appendix). Each can be Run All independently. Run with `uv run jupyter lab notebooks/wafer_yield/01_feature_analysis.ipynb` from the repo root.

## Data & git rules

- `datasets/` (except `README.md`) and `models/` (except `.gitkeep`) are gitignored — real data and trained models are never committed. Register any new dataset in `datasets/README.md` (description, license, source).
- Fetch wafer data with `uv run python scripts/download_wafer_data.py` (downloads into `datasets/wafer_probe/` + SHA256 check).
- Docs, notebook markdown cells, and code comments are written in Chinese; identifiers, library names, and path placeholders stay in English.
- `README.md` badges still contain a `your-github-username` placeholder to replace before release.
