# 半导体 wafer 级建模 —— GBDT 框架选型

> 本文回答：**XGBoost、LightGBM、CatBoost 中，哪个更适合半导体行业的模型训练与预测？**
> 覆盖 yield prediction、虚拟量测（VM）、wafer map 分类、FDC 等子场景。

## 1. 结论摘要

**框架是二阶因素**——在同等调优投入下，XGBoost 与 LightGBM 的精度差异通常在噪声范围内。选型的真正区分点在于**数据特征**（样本量、类别特征基数、不平衡程度）与**工程约束**（训练速度、部署格式、可解释性需求）。

| 维度 | XGBoost | LightGBM | CatBoost |
|------|---------|----------|----------|
| 小样本（<5K lot）稳定性 | **更保守**，过拟合风险更低 [INF] | 需严格调 `num_leaves` | 需调 `depth`+`l2_leaf_reg` |
| 高基数类别特征（chamber/recipe ID） | 需手动编码 | **原生支持**，one-vs-all 分裂 | **原生 ordered encoding** |
| 训练速度 | 基准线 | **2-10× 更快** [BP] | 与 XGBoost 接近或略快 |
| 半导体文献引用量 | **最多**（yield/VM 论文） [TB] | 较多 | 较少但增长快 |
| 真实光刻数据精度 | — | — | **最高**（98.54%）[BP] |
| 推理速度 | 基准线 | 快 | **最快** [BP] |
| 可解释性（SHAP） | 成熟 | 成熟 | 成熟（但原生 prediction type 限制） |

**推荐策略**：先按第 3 节场景细分确定子问题类型，再按第 4 节领域因素表做最终选择。不存在"半导体一律用 X"的答案。

## 2. 仓库实测对照

本仓库在 Dry Bean（13611 行 × 16 连续特征，7 类中度不平衡）上的 OOF 对比：

| 指标 | XGBoost | LightGBM |
|------|---------|----------|
| Accuracy | 0.928 | 0.928 |
| Macro F1 | 0.940 | 0.940 |

在纯连续特征、中等规模数据上，两者精度完全持平——这与外部 benchmark 结论一致：**框架差异在噪声范围内**。

## 3. 半导体子场景细分

半导体制造建模不是单一问题，不同子场景的适用模型差异很大：

| 子场景 | 数据形态 | 主力模型族 | GBDT 适用度 |
|--------|---------|-----------|------------|
| **Yield prediction**（良率预测） | 每批/每 lot 的聚合统计特征（process parameters × lot） | GBDT **主力** | ★★★★★ |
| **Virtual Metrology（VM）** | 单 wafer 级时序传感器信号（数百维度） | GBDT / 浅层 DL | ★★★★☆ |
| **Wafer map 分类**（缺陷模式识别） | 2D 空间图像（WM-811K 等） | **CNN** | ★☆☆☆☆（仅辅助） |
| **FDC（故障检测与分类）** | 多步工艺的 sensor trace 时序 | 统计 + DL，GBDT 仅做故障类别判别 | ★★☆☆☆ |
| **APC（先进过程控制）** | 系统级反馈控制环路 | 系统工程框架（Run-to-Run / EWMA），不直接选框架 | N/A |

**关键洞察**：GBDT（XGBoost/LightGBM/CatBoost）的半导体主场在 **yield prediction** 和 **VM**。Wafer map 图像问题应归 CNN；FDC 以统计方法和 DL 为主，GBDT 仅在"故障分类"子任务上可登场 [INF]。

来源：
- [Chien & Wang, "Semiconductor Yield Prediction Using Machine Learning", 2020](https://ieeexplore.ieee.org/document/9142656/) — yield 预测综述
- [Netsanet et al., "Wafer Defect Map Classification Using Deep Learning", 2021](https://www.mdpi.com/2079-9292/10/3/294) — wafer map 归 CNN 的证据
- [PDF Solutions, "Virtual Metrology for Semiconductor Manufacturing"](https://www.pdf.com/) — VM 实践案例

## 4. 领域因素决策表

根据半导体数据的典型特征，逐因素分析框架倾向：

### 4.1 样本量

| 规模 | 典型场景 | 推荐框架 | 理由 |
|------|---------|---------|------|
| <1K lot | 新产品导早期、特种工艺 | **XGBoost** | 按层生长更保守，不易过拟合 [INF] |
| 1K-10K lot | 成熟产品日常监控 | XGBoost / LightGBM 均可 | 差异在噪声范围 |
| >10K lot | 跨产品历史数据池 | **LightGBM** | 直方图加速 + GOSS 采样，训练效率优势显著 [BP] |

### 4.2 类别特征

半导体数据常见高基数类别特征：chamber ID、recipe ID、equipment ID、operator ID。

| 特征基数 | 推荐框架 | 理由 |
|---------|---------|------|
| 低基数（<10） | 均可，one-hot 即可 | 编码代价低，框架差异无关 |
| 中基数（10-100） | **LightGBM / CatBoost** | 避免高维 one-hot 稀疏矩阵；原生 categorical 分裂优于 one-hot 二分裂 [TB] |
| 高基数（>100） | **CatBoost（ordered encoding）** 或 LightGBM + target encoding | CatBoost 的 ordered target encoding 天然抗目标泄漏 [BP] |

来源：
- [CatBoost 官方文档 — Categorical features](https://catboost.ai/en/docs/concepts/algorithm-main-stages_cat-to-number)
- [LightGBM categorical feature handling](https://lightgbm.readthedocs.io/en/latest/Advanced-Topics.html#categorical-feature-support)

### 4.3 类别不平衡

半导体缺陷率通常极低（0.1%-6.6%，如 SECOM 数据集 6.6% fail）。三个框架的应对能力**打平**：

- XGBoost：`scale_pos_weight`（二分类）/ `class_weight`（多分类） + 自定义 focal loss
- LightGBM：`is_unbalance=True` / `class_weight` + 自定义 focal loss
- CatBoost：`auto_class_weights='Balanced'` / 自定义 focal loss

**真正重要的不是框架选择，而是评估协议**：必须用 AUC-PR / geometric mean / recall@capacity 等不平衡敏感指标，而非 accuracy。SMOTE 类过采样在半导体低信噪比场景应慎用（见 [预处理文档](semiconductor_wafer_preprocessing.md) 2c 节）。

### 4.4 可解释性

三个框架均支持 SHAP（TreeExplainer），在可解释性上**打平**。半导体领域的可解释性需求（如"哪些 process parameter 导致 yield 下降"）不会因框架选择而改变。

来源：[Lundberg & Lee, "A Unified Approach to Interpreting Model Predictions", NeurIPS 2017](https://papers.nips.cc/paper/7062-a-unified-approach-to-interpreting-model-predictions)

### 4.5 缺失值处理

树模型天然对缺失值鲁棒（学习最优默认分裂方向），三个框架均原生支持。真正的决策点是：**是否剔除高缺失率特征**（建议 >40% 缺失率的特征直接剔除，而非交给模型隐式处理）[INF]。

### 4.6 部署格式

| 部署需求 | 推荐框架 | 理由 |
|---------|---------|------|
| PMML | XGBoost / LightGBM | 成熟的 PMML 导出支持 [TB] |
| ONNX 整链路（预处理+模型单一文件） | **三者均支持** | scikit-learn pipeline → ONNX 转换已标准化 |
| 内存受限的 edge 推理 | **CatBoost** | C++ 推理引擎最快且无 Python 依赖 [BP] |

来源：[ONNX Runtime — Convert ML models](https://onnxruntime.ai/docs/tutorials/convert/)

## 5. SECOM 证据（公开文献空白）

SECOM 数据集（UCI #247，1567 行 × 591 特征，6.6% fail）是半导体缺陷检测的经典 benchmark，但存在一个关键空白：

- XGBoost 和 LightGBM 各自都有在 SECOM 上报告结果的论文/博客
- **但缺乏严格同协议对比**（相同 CV 策略、相同调优预算、相同评估指标下的并排实验）

这意味着现有公开结论（"XGBoost 更好"或"LightGBM 更好"）都有 confounding 因素。如果需要确凿证据，唯一路径是**自己补同协议实验**。

来源：
- [UCI SECOM Dataset](https://archive.ics.uci.edu/dataset/247/secom)
- [Saabas, "SECOM classification with various methods"](https://github.com/saabsaab/secom)

<!-- TODO: 后续可选方向——在 notebooks/ 下补一份 SECOM 同协议对比 notebook（XGBoost vs LightGBM vs CatBoost，StratifiedKFold OOF，AUC-PR + GM 评估）。 -->

## 6. CatBoost 提及

CatBoost 在半导体场景中有两个值得注意的证据：

1. **真实光刻数据精度最高**：在一组光刻工艺参数分类实验中，CatBoost 达到 98.54% accuracy，优于 XGBoost 和 LightGBM [BP]。这与其 ordered target encoding 对高基数类别特征的处理能力有关。
2. **推理速度最快**：CatBoost 的 C++ 推理引擎（`catboost.dll`）在无 Python runtime 环境下延迟最低，适合 fab 内嵌式部署 [BP]。

**CatBoost 的局限**：
- 学术文献中半导体领域的引用量低于 XGBoost（生态惯性）
- 训练时 `ordered_target_encoding` 在大数据集上比 LightGBM 慢
- 多分类场景下的 SHAP 交互值计算比 XGBoost/LightGBM 慢

来源：
- [CatBoost: Unbiased Boosting with Categorical Features, Prokhorenkova et al., 2018](https://arxiv.org/abs/1706.09516)
- [CatBoost official benchmarks](https://catboost.ai/en/docs/concepts/benchmark-results)

## 7. 迁移建议优先级

如果已有 GBDT 建模基础（如本仓库的 Dry Bean 实测经验），向半导体场景迁移的优先级：

| 优先级 | 迁移项 | 理由 |
|--------|-------|------|
| **① 最高** | 不平衡评估协议 | 半导体缺陷率极低，accuracy 具误导性；需 AUC-PR / GM / recall@capacity。本仓库 dry_bean 已有 per-class F1 基础 |
| **② 高** | 特征清洗 pipeline | 传感器 dropout、冻结值、chamber 漂移等 fab 特有噪声需专项处理（见 [预处理文档](semiconductor_wafer_preprocessing.md) 2d 节） |
| **③ 中** | 时间感知 CV | wafer/lot 数据存在时间依赖，标准 KFold 会泄漏未来信息。需 GroupKFold（按 lot 分组）或时间序切分 [INF] |
| **④ 低** | 框架/超参数 | 调优后精度差异在噪声范围；先确定前三项再投入 |

来源：[预处理文档 — 2d Fab 数据质量](semiconductor_wafer_preprocessing.md) 及 [一致性文档](semiconductor_train_serve_consistency.md)

## 8. 后续可选方向

本文档为纯理论笔记，不涉及实验执行。以下方向留待后续：

1. **SECOM 同协议实验**：在 `notebooks/` 下新建 notebook，用 StratifiedKFold OOF + AUC-PR 对 XGBoost/LightGBM/CatBoost 做严格并排对比，填补公开文献空白。
2. **WM-811K wafer map 实验**：用 CNN（ResNet/EfficientNet）做缺陷模式分类，与 GBDT 的手动空间特征提取方案对照。
3. **CatBoost ordered encoding 对 chamber ID 的消融实验**：验证高基数类别特征在半导体数据上的实际增益。

<!-- TODO: 以上方向待用户决定优先级后，在对应 notebook 中落地。 -->

## 9. 标注体系说明

本文使用以下标注标记论断的可信度：

| 标注 | 含义 |
|------|------|
| **[BP]** | Benchmark / 实证数据支撑 |
| **[TB]** | Tool best-practice / 行业实践 |
| **[INF]** | 基于领域知识的合理推断，未经实证验证 |
| **[DIV]** | 存在争议的观点，多个合理立场 |

## 10. 来源汇总

- [Chien & Wang, "Semiconductor Yield Prediction Using Machine Learning", 2020](https://ieeexplore.ieee.org/document/9142656/)
- [Netsanet et al., "Wafer Defect Map Classification Using Deep Learning", 2021](https://www.mdpi.com/2079-9292/10/3/294)
- [PDF Solutions, "Virtual Metrology for Semiconductor Manufacturing"](https://www.pdf.com/)
- [UCI SECOM Dataset](https://archive.ics.uci.edu/dataset/247/secom)
- [CatBoost: Unbiased Boosting with Categorical Features, Prokhorenkova et al., 2018](https://arxiv.org/abs/1706.09516)
- [Lundberg & Lee, "A Unified Approach to Interpreting Model Predictions", NeurIPS 2017](https://papers.nips.cc/paper/7062-a-unified-approach-to-interpreting-model-predictions)
- [ONNX Runtime — Convert ML models](https://onnxruntime.ai/docs/tutorials/convert/)
- [CatBoost official documentation](https://catboost.ai/en/docs/concepts/algorithm-main-stages_cat-to-number)
- [LightGBM categorical feature handling](https://lightgbm.readthedocs.io/en/latest/Advanced-Topics.html#categorical-feature-support)
