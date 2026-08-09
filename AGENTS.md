# AGENTS.md

个人 ML 算法学习日志（梯度提升**多分类**：XGBoost / LightGBM）。理论笔记在 `docs/`，
实验 notebook 在 `notebooks/`。纯 notebook 项目，无 `src/` 包、无 CLI。每份 notebook
自包含（工具函数 + Plotly 绘图内联），可独立 Run All。

## Environment & commands

- Python 3.14，`uv` + `pyproject.toml` 管理。禁止 `pip install`；依赖用 `uv add <pkg>`
  （开发依赖 `uv add --group dev <pkg>`）。一切通过 `uv run <cmd>` 运行。
- `[tool.uv] package = false`——无可构建包，只有 notebook。
- macOS 需 `brew install libomp` 才能 import XGBoost/LightGBM。
- 无 pytest / lint / typecheck。编辑 notebook 后校验 JSON 合法：
  ```bash
  uv run python -c "import json,glob;[json.load(open(f)) for f in glob.glob('notebooks/**/*.ipynb',recursive=True)];print('OK')"
  ```
- 单份 notebook 冒烟测试：
  ```bash
  uv run jupyter nbconvert --to notebook --execute notebooks/<path>.ipynb --output /tmp/out.ipynb
  ```

## Layout & conventions

- 从仓库根运行 notebook，使 `ROOT` 检测（`notebooks/` marker）解析到 `datasets/`。
- `notebooks/dry_bean/` 是入门主线（Dry Bean 7 类多分类）：
  - `01_feature_analysis.ipynb`（EDA：类别分布、不平衡、量纲、相关性、单特征判别力）
  - `02_xgboost.ipynb`（XGBoost 多分类 + StratifiedKFold OOF + 混淆矩阵 + per-class F1 + SHAP）
  - `03_lightgbm.ipynb`（LightGBM 多分类，同协议，与 02 对照精度/速度/重要性）
- `notebooks/covertype/` 是进阶主线（Forest Cover Type 7 类，581012 行、极度不平衡 103×）：
  - `01/02/03` 与 dry_bean 同三段式协议；`.data` 无表头，notebook 内补列名读取
  - 默认 `SAMPLE_FRAC=0.2` 分层抽样训练（控制单机耗时），改 `1.0` 走全量
- 每份 notebook 内联所需特征/评估/绘图助手（Plotly 可视化；SHAP 图用 matplotlib）。
- `docs/xgboost_theory.md`、`docs/lightgbm_advantages.md`、`docs/comparison_xgb_lgb.md`
  是理论笔记，待用 dry_bean 实测数据充实。

## Data & git rules

- `datasets/dry_bean/dry_bean.csv`（Dry Bean，CC BY 4.0）已入库，notebook 用 `pd.read_csv` 离线读，
  **禁止用 `sklearn.fetch_*` 联网下载**（可复现性的硬约束）。新增数据先按
  `datasets/README.md` 登记并放行 `.gitignore`。
- `models/`（除 `.gitkeep`）保持 gitignore——训练产物永不提交。
- 文档、notebook markdown、代码注释用中文；标识符、库名、路径占位符保留英文。
