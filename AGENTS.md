# AGENTS.md

一个 ML 算法学习日志（梯度提升：XGBoost / LightGBM）。README 与全套 checkboxes 在 `README.md`；交接上下文先读 `HANDOFF.md`（中文）。

## 环境与命令

- Python 3.14，用 `uv` + `pyproject.toml` 管理，不要直接 `pip install`。加载环境用 `uv run <cmd>`；装依赖一律 `uv add <pkg>`（开发依赖加 `--group dev`），禁止改回 requirements.txt。
- macOS 上跑 XGBoost 前必须 `brew install libomp`（OpenMP 运行时）。
- 验证命令（仓库没有 pytest/lint/typecheck）：
  ```bash
  uv run python -m py_compile src/*.py src/utils/*.py   # 改完 py 后必跑
  uv run python -c "import json,glob;[json.load(open(f)) for f in glob.glob('notebooks/**/*.ipynb',recursive=True)];print('OK')"
  ```

## 目录结构与导入约定

- 顶层包是 `src/`（train / predict / utils），notebook 与脚本统一用**绝对导入** `from src.utils...` / `from src.train import ...`，严禁 `import utils`。运行前须在仓库根目录（这是相对路径与导入生效的前提）。
- `src/ml_algorithm_deepdive/` 是独立的占位包，仅用来注册 CLI 入口 `ml-algorithm-deepdive`（`__init__.py:main` 目前只 print 占位文本，不计入正式代码）。

## 核心接口 `src/train.py`

- `train_model(library, X_train, y_train, X_val=None, y_val=None, params=None, early_stopping_rounds=50, verbose=True)` 只支持 `library ∈ {"xgboost","lightgbm"}`。
- 加新算法（如 CatBoost）：改 `SUPPORTED_LIBRARIES` + `_build_model()`；模型选回归/分类依据 `params["objective"]` 是否含 `"reg"`。

## 注意点

- `src/utils/metrics.py` 的 `evaluate_model`：auto 判定任务时分类/回归由 `np.unique(y).size <= 2` 决定，回归返回 mse/rmse/mae/r2、分类返回 accuracy/roc_auc，键名不同不要用错。
- Notebook 是「模板」而非产出：README 里的 6 个 notebook 有的是骨架（`DATA_PATH`/`TARGET_COLUMN`/`CATEGORICAL_COLUMNS` 全是占位符，需按 `datasets/README.md` 中的 `insurance.csv` 及列名回填），代码单元格注释用箭头标记待改处（`<-- change me`）；**不要**向 notebook 嵌入真实数据或明文路径之外的敏感信息。
- `datasets/`（除 README.md）与 `models/`（除 .gitkeep）都被 gitignore，真实数据/模型永不提交；新增数据先按 `datasets/README.md` 的模板登记描述、license、来源。
- Markdown 单元格写作语言：docs/、notebook 与代码注释一律使用中文；保留代码标识符、库名与路径占位符的英文原文。

## 杂项

- `README.md` 徽章里有 `your-github-username` 占位符，发布前需替换，不要遗留新副本。
- 仓库尚无任何 commit（文件已 staged）；若你新建文件，先 `git status` 确认，避免把 `datasets/*.csv`、`.venv` 等不该进仓库的文件加进去。