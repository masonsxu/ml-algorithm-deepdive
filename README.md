# ML Algorithm Deep Dive

个人机器学习算法学习日志。当前主线：用 XGBoost 与 LightGBM 在 **Dry Bean 数据集**上
完成一个完整的**多分类**建模流程——特征分析、训练、评估、可视化与可解释性。

## 学习主线：Dry Bean 7 类干豆识别

数据集 `datasets/dry_bean/dry_bean.csv`（[UCI #602](https://archive.ics.uci.edu/dataset/602/dry+bean+dataset)，
CC BY 4.0；13611 行 × 17 列，16 个形态学特征 + 7 类品种标签）。以静态 CSV 入库，
离线 `pd.read_csv` 即可读取，不依赖任何运行时联网下载。

| Notebook | 内容 |
| --- | --- |
| `notebooks/dry_bean/01_feature_analysis.ipynb` | EDA：7 类分布与不平衡、量纲、相关性、单特征判别力（ANOVA F） |
| `notebooks/dry_bean/02_xgboost.ipynb` | XGBoost 多分类：StratifiedKFold OOF、混淆矩阵、per-class F1、SHAP |
| `notebooks/dry_bean/03_lightgbm.ipynb` | LightGBM 多分类：同协议训练，与 02 对照精度/速度/重要性 |

每份 notebook 自包含（工具函数内联、Plotly 可视化、SHAP 用 matplotlib），按顺序 Run All
即可独立复现。基线 OOF 指标：XGBoost accuracy 0.928 / macroF1 0.940，LightGBM accuracy 0.928 / macroF1 0.940。

## 进阶主线：Forest Cover Type 7 类森林覆盖（大规模 + 极度不平衡）

对照数据集 `datasets/covertype/covtype.data`（[UCI #31](https://archive.ics.uci.edu/dataset/31/covertype)，
581012 行 × 55 列）。原始文件为**无表头 CSV**，notebook 内按 `covtype.info` 的列定义
手动补 55 个列名读取。与 Dry Bean（13K 行、6.8× 中度不平衡、纯连续特征）形成对照：
大规模、103× 极度不平衡、连续+二值混合特征。

| Notebook | 内容 |
| --- | --- |
| `notebooks/covertype/01_feature_analysis.ipynb` | EDA：103× 极度不平衡、连续+二值混合特征、稀疏 Soil_Type |
| `notebooks/covertype/02_xgboost.ipynb` | XGBoost 多分类（默认分层抽样 20% 训练） |
| `notebooks/covertype/03_lightgbm.ipynb` | LightGBM 多分类，与 02 对照速度/精度 |

默认分层抽样 20%（~11.6 万行）训练以控制单机耗时；改 `SAMPLE_FRAC=1.0` 全量（581012）。

## 环境

- Python 3.14，`uv` 管理依赖。`uv sync` 安装，`uv run jupyter notebook` 启动。
- macOS 跑 XGBoost/LightGBM 前需 `brew install libomp`。
- 纯 notebook 项目，无 `src/` 包、无 CLI。

## 仓库结构

```
datasets/dry_bean/dry_bean.csv   Dry Bean 数据（CC BY 4.0）
datasets/README.md           数据集登记（描述、license、来源）
docs/                        理论笔记（xgboost / lightgbm / 对比）
notebooks/dry_bean/          01 特征分析 → 02 XGBoost → 03 LightGBM
pyproject.toml               uv 依赖（[tool.uv] package = false）
```

## 数据来源

Dry Bean（Koklu & Ozkin），[UCI ML Repository #602](https://archive.ics.uci.edu/dataset/602/dry+bean+dataset)，
CC BY 4.0。由原始 `Dry_Bean_Dataset.xlsx` 经 `pandas.read_excel` 转为 CSV（无内容改动），
登记与字段说明见 `datasets/README.md`。
