# about.md

一个 ML 算法学习日志（梯度提升：XGBoost / LightGBM）。README 与全套 checkboxes 在 `README.md`；交接上下文先读 `HANDOFF.md`（中文）。

## 环境与命令

- Python 3.14，用 `uv` + `pyproject.toml` 管理，不要直接 `pip install`。加载环境用 `uv run <cmd>`；装依赖一律 `uv add <pkg>`（开发依赖加 `--group dev`），禁止改回 requirements.txt。
- `pyproject.toml` 中 `[tool.uv] package = false` —— 本项目是**纯 notebook 项目**，无 `src/` 包，无 CLI。
- macOS 上跑 XGBoost 前必须 `brew install libomp`（OpenMP 运行时）。
- 验证命令（仓库没有 pytest/lint/typecheck）：
  ```bash
  uv run python -c "import json,glob;[json.load(open(f)) for f in glob.glob('notebooks/**/*.ipynb',recursive=True)];print('OK')"
  ```

## 目录结构与约定

- 顶层只有 `docs/`、`notebooks/`、`datasets/`、`models/`，无 `src/` 或 `scripts/`。
- `notebooks/wafer_yield/` 的每份报告都自包含：特征/评估/绘图工具函数内联在「工具函数」cell 里（Plotly 版绘图；SHAP 图用 matplotlib），Run All 即可独立复现。数据准备做成 `00_download_wafer_data.ipynb`（下载 + SHA256 校验）。
- `notebooks/xgboost/` 与 `notebooks/lightgbm/` 是模板而非产出：`DATA_PATH`/`TARGET_COLUMN`/`CATEGORICAL_COLUMNS` 是占位符，需按 `datasets/README.md` 的 `insurance.csv`（目标 `charges`）回填。

## 注意点

- Notebook 是「模板」而非产出：代码单元格注释用箭头标记待改处（`<-- change me`）；**不要**向 notebook 嵌入真实数据或明文路径之外的敏感信息。
- `datasets/` 现纳入版本控制（`insurance.csv`、`wafer_probe/`）：新增数据先按 `datasets/README.md` 的模板登记描述、license、来源，并放开 `.gitignore` 对应条目。`models/`（除 .gitkeep）仍被 gitignore，训练模型永不提交。
- Markdown 单元格写作语言：docs/、notebook 与代码注释一律使用中文；保留代码标识符、库名与路径占位符的英文原文。

## 杂项

- `README.md` 徽章里有 `your-github-username` 占位符，发布前需替换，不要遗留新副本。
- 仓库尚无任何 commit（文件已 staged）；若你新建文件，先 `git status` 确认，避免把 `datasets/*.csv`、`.venv` 等不该进仓库的文件加进去。