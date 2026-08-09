# 🧠 ML Algorithm Deep Dive

> 一场系统、动手实践的机器学习算法学习之旅 —— 从**梯度提升机（XGBoost 与
> LightGBM）** 开始 —— 打通**理论**与**实践**之间的鸿沟。

无论你是想重新学习提升算法的数学原理，还是在寻找可复现的基准测试代码，
这个仓库都是一本活的学习日志：每个算法都会配一篇**理论笔记**、一个**实验
notebook** 和一个**干净可复用的模块**。

---

## ✅ 徽章

| Python | License | 最近提交 | 状态 |
| ------ | ------- | ----------- | ------ |
| ![Python](https://img.shields.io/badge/python-3.14-blue) | [![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE) | [![GitHub last commit](https://img.shields.io/github/last-commit/masonsxu/ml-algorithm-deepdive)](https://github.com/masonsxu/ml-algorithm-deepdive) | [![PRs Welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](https://github.com/masonsxu/ml-algorithm-deepdive) |

---

## 🧭 这是什么？

本仓库记录了一条**结构化的学习路径**。我们覆盖的每个算法都有：

1. 📖 **理论** —— 可读、少数学公式的笔记，解释它是*如何*工作的。
2. 🔬 **实验** —— 带可复现代码的 Jupyter notebooks（纯 notebook 项目，无 `src/` 包）。
3. ⚖️ **对比** —— 诚实的横向对比基准（速度、内存、准确率）。
4. 🗂️ **自包含 notebook** —— 每个报告的实验逐本内联所需函数，可独立 Run All。

明确的目标是**从理论理解过渡到实际应用**：读懂概念，跑通实验，记录你学到的
东西，然后进入下一个算法。

---

## 📌 项目声明

> **本仓库是个人学习笔记**，用于记录梯度提升算法的理论与实践探索，**非生产级代码**，
> 不提供任何担保（详见 [LICENSE](LICENSE)）。

- **数据与代码来源**：晶圆良率实战（`notebooks/wafer_yield/`）使用的数据集与部分分析
  思路参考自 [SparrowChang/Machine-learning-project](https://github.com/SparrowChang/Machine-learning-project)；
  该上游仓库未声明 License，本仓库仅作学习用途，数据集登记见 `datasets/README.md`。
- **开源协议**：代码与文档遵循 **MIT License**（[LICENSE](LICENSE)）。

---

## 🗺️ 学习路线图

### 理论与笔记
- [x] 梯度提升基础 —— `docs/xgboost_theory.md`
- [x] XGBoost vs LightGBM —— 两者的差异 —— `docs/comparison_xgb_lgb.md`
- [ ] LightGBM 设计（直方图分裂、GOSS、EFB）—— `docs/lightgbm_advantages.md`（撰写中）

### XGBoost
- [x] 基线模型 —— `notebooks/xgboost/01_baseline_model.ipynb`
- [ ] 超参数调优（Optuna）—— `notebooks/xgboost/02_hyperparameter_tuning.ipynb`
- [ ] 特征分析（SHAP）—— `notebooks/xgboost/03_feature_analysis.ipynb`

### LightGBM
- [x] 基线模型 —— `notebooks/lightgbm/01_baseline_model.ipynb`
- [ ] 类别编码 —— `notebooks/lightgbm/02_categorical_encoding.ipynb`
- [ ] 性能基准 —— `notebooks/lightgbm/03_performance_benchmark.ipynb`

### 下一步
- [ ] CatBoost —— 原生类别处理与 Ordered Boosting
- [ ] 基于直方图的基线（HistGradientBoosting）
- [ ] 深入：XGBoost 内部实现（近似分裂查找）
- [ ] 集成三大梯度提升器（stacking）

### 晶圆良率实战（真实数据）
- [x] 数据准备 —— `notebooks/wafer_yield/00_download_wafer_data.ipynb`
- [x] 特征分析 —— `notebooks/wafer_yield/01_feature_analysis.ipynb`
- [x] XGBoost 训练+预测+可视化 —— `notebooks/wafer_yield/02_xgboost.ipynb`
- [x] LightGBM + 空间维度特征 —— `notebooks/wafer_yield/03_lightgbm.ipynb`

---

## 🧰 技术栈

| 层面 | 工具 |
| --- | --- |
| **算法** | XGBoost、LightGBM（CatBoost 计划中） |
| **数据** | pandas、numpy |
| **建模** | scikit-learn |
| **超参数** | Optuna |
| **可解释性** | SHAP |
| **可视化** | Plotly（SHAP 图使用 matplotlib） |
| **实验** | Jupyter notebooks（纯 notebook 项目） |

---

## 🚀 快速开始

### 1. 用 uv 克隆并安装

```bash
git clone https://github.com/masonsxu/ml-algorithm-deepdive.git
cd ml-algorithm-deepdive

uv sync                        # 安装运行依赖 + 开发依赖（含 Jupyter）
```

> 依赖全部由 `pyproject.toml` 管理，无需手动激活虚拟环境。
> macOS 运行 XGBoost 需先装 OpenMP 运行时：`brew install libomp`。

### 2. 添加数据集

把真实数据放进 `datasets/`（新数据需登记到 `datasets/README.md` 并在 `.gitignore` 放行后提交）：

```bash
cp /path/to/your/data.csv datasets/
```

晶圆数据的下载已做成本 notebook（含 SHA256 校验）：
`notebooks/wafer_yield/00_download_wafer_data.ipynb`。

相应地更新 notebook 中的 `DATA_PATH` 占位符。

### 3. 运行 notebook（纯 notebook 项目）

每个 notebook 自包含（工具函数内联，plotly 绘图），可直接 Run All：

```bash
uv run jupyter notebook notebooks/wafer_yield/01_feature_analysis.ipynb
```

---

## 🗃️ 仓库结构

```
ml-algorithm-deepdive/
├── docs/                  # 理论笔记（XGBoost、LightGBM、对比）
├── notebooks/
│   ├── xgboost/           # 基线 → 调参 → 特征分析（模板）
│   ├── lightgbm/          # 基线 → 类别 → 基准测试（模板）
│   └── wafer_yield/       # 晶圆良率实战：00 下载 → 01 特征分析 → 02 XGB → 03 LGB
├── datasets/              # 真实数据与登记说明（已入库）
├── models/                # 序列化模型（已被 git 忽略）
├── pyproject.toml         # uv / Python 依赖管理
└── LICENSE                # MIT
```

---

## 🤝 贡献、反馈与收获

想交叉验证某项基准测试、修正文档中的数学笔误，或建议下一个深入研究的算法？
欢迎提 issue 或 PR —— 所有贡献都受欢迎。

**记住：** 最好的学习方式，是在*你自己的*数据上亲手运行这些 notebook。
学习愉快！🚀

<sup>本仓库是一本公开的学习日志 —— notebooks 是可用的入门模板，并非
生产级 pipeline。</sup>