# 🤝 接力文档（Handoff）— ml-algorithm-deepdive

> 本文件用于向**下一个接手的 Agent / 开发者**交接工作。请先通读本文件，
> 再按「待办任务」继续推进。

---

## 1. 项目概况

- **仓库名**：`ml-algorithm-deepdive`
- **定位**：机器学习算法学习日志，首个主题为 **梯度提升（XGBoost 与 LightGBM）**，
  强调「理论 → 实践」的过渡。
- **语言/环境**：Python 3.14（`uv` 管理，`.python-version` 固定版本），
  以 Jupyter Notebooks 为核心实验载体。
- **当前 git 状态**：`git init` 已完成，21 个文件已 `git add`（暂存），
  **尚未提交任何 commit**。

---

## 2. 目录结构与现状（已完成 ✅）

```
ml-algorithm-deepdive/
├── docs/                      ✅ 已完成，内容为整理后的理论笔记
│   ├── xgboost_theory.md          （含目标函数、二级导数、正则化等）
│   ├── lightgbm_advantages.md     （Hist / GOSS / EFB / 原生类别特征）
│   └── comparison_xgb_lgb.md      （对比表模板 + 待填测量协议）
├── notebooks/
│   ├── xgboost/
│   │   ├── 01_baseline_model.ipynb        ✅ 完整可用逻辑
│   │   ├── 02_hyperparameter_tuning.ipynb ✅ Optuna 框架
│   │   └── 03_feature_analysis.ipynb      ✅ 重要性 + SHAP
│   └── lightgbm/
│       ├── 01_baseline_model.ipynb        ✅ 早期停止
│       ├── 02_categorical_encoding.ipynb  ✅ 原生 vs 标签编码对比
│       └── 03_performance_benchmark.ipynb ✅ 计时 + 峰值内存
├── src/                               ✅ 全部通过 py_compile 检查
│   ├── __init__.py
│   ├── train.py          # unified train_model() 兼容 XGB/LGB
│   ├── predict.py        # load_model / predict / predict_and_save
│   └── utils/
│       ├── __init__.py
│       ├── data_loader.py   # load_data / load_and_split / split_data
│       └── metrics.py       # evaluate_model 自动识别任务类型
├── datasets/README.md      ✅（真实数据文件被 gitignore，不放仓库）
├── models/.gitkeep         ✅（序列化模型被 gitignore）
├── pyproject.toml        ✅ 依赖（11 个运行 + 2 个开发）迁自原 requirements.txt
├── .python-version       ✅ 固定 Python 3.14（uv 自动下载/使用）
├── .gitignore              ✅ 标准 Python + 专用规则
├── README.md               ✅ 徽章/路线图/技术栈/快速开始
└── LICENSE                 ✅ MIT（年份 2026）
```

---

## 3. 遗留占位符 / 未完成项 ⚠️

接手的 Agent 应处理以下占位内容（真实执行前必须替换）：

| 位置 | 内容 | 说明 |
| --- | --- | --- |
| `README.md` | 徽章链接里的 `your-github-username` | 需替换为用户真实 GitHub 用户名 |
| `notebooks/*/01_baseline_model.ipynb` 等 | `DATA_PATH = "../datasets/your_dataset.csv"` | 所有 6 个 notebook 的占位路径 |
| `notebooks/*` 内 | `TARGET_COLUMN = "target"`、`CATEGORICAL_COLUMNS = [...]` | 按真实数据列名填写 |
| `README.md` 路线图 | 大量 `[ ]` 未勾选项（CatBoost、HistGradientBoosting、XGBoost 近似分裂等）| 待未来学习推进 |
| 所有 notebook | `execution_count: null`、无输出 | 尚未执行过（合理，因为无真实数据）|

### 已知的占位设计决策（勿当作 bug）：
- **Notebook 故意不造假数据** — 只写结构逻辑，数据路径全部留占位符。
- `.gitignore` 忽略了 `/datasets/*` 和 `/models/*`，但用 `!` 白名单保留了
  `README.md` / `.gitkeep` 以保住目录骨架。
- `README.md` 中英文大写/小写经修改后未发现明显错别字（上次已修复两处）。

---

## 4. 建议的下一步任务（接棒人）👉

按优先级排序：

1. **[高] 首次提交（commit）**：当前所有文件已暂存但未提交。
   ```bash
   git -C /Volumes/Vault/Projects/github/ml-algorithm-deepdive \
       commit -m "feat: scaffold ml-algorithm-deepdive learning journal"
   ```
2. **[高] 准备真实数据集**：让用户提供或通过 API 获取数据集 → 放 `datasets/`，
   同步替换各 notebook 的 `DATA_PATH` 与 `TARGET_COLUMN`。
3. **[中] 运行验证**：执行 `uv sync` 安装全部依赖（无需激活 venv），
   依次跑通 XGBoost / LightGBM 的 01 基线 notebook，确认 `src/` 模块可导入。
4. **[中] 回填对比表**：用 `03_performance_benchmark.ipynb` 的实测数据，
   更新 `docs/comparison_xgb_lgb.md` 中的空白行与 Notes。
5. **[低] 可选增强**：为 README 加 GitHub Actions CI（冒烟测试 01 基线）；
   或将手写 `train.py` 的 CLI 子命令补齐（目前仅 `__main__` 打印占位）。

---

## 5. 关键技术约定（接棒的 Agent 务必遵守）

- **导入方式**：notebook 与脚本通过 `from src.utils... import ...` 使用包绝对导入，
  运行须在仓库根目录执行 `python -m ...` 或配置 PYTHONPATH，勿写成 `import utils.*`。
- **train_model() 接口**（`src/train.py`）：
  ```python
  train_model(library, X_train, y_train, X_val=None, y_val=None,
              params=None, early_stopping_rounds=50, verbose=True)
  ```
  仅支持 `library ∈ {"xgboost", "lightgbm"}`；写新算法（如 CatBoost）时
  请在此函数按同模式扩展 `SUPPORTED_LIBRARIES` 与 `_build_model()`。
- **notebook 风格**：Markdown 单元格用中文标题 + 分步骤说明；代码单元格
  用「占位符 + 注释」结构，**不要**嵌入真实敏感数据。
- **依赖版本**：`pyproject.toml` 已给出下限版本，升级框架大版本前先跑
  两个 01 基线 notebook 做回归核对；新增依赖一律 `uv add <pkg>`（开发依赖
  加 `--group dev`），不要改回 requirements.txt。

---

## 6. 快速复核命令

```bash
# 语法检查（新增 python 文件后必跑）
uv run python -m py_compile src/*.py src/utils/*.py

# notebook JSON 有效性（生成脚本曾在 /tmp/gen_nbs.py，可复用）
uv run python -c "import json,glob; [json.load(open(f)) for f in glob.glob('notebooks/**/*.ipynb', recursive=True)]; print('OK')"
```

---

如需新增文档或打断点，直接以本文为锚点更新即可。祝接棒顺利 🚀