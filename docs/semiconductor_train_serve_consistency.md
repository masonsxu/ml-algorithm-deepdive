# 半导体 wafer 级建模 —— 训练/预测数据一致性

> 本文回答：**训练与预测的数据处理手法是否必须完全一致？能否像大模型一样训练超大模型、预测时兼容实际数据？**
> 结论：**必须一致，不存在大模型式的兼容**。本文给出论证、工程解法与大模型类比辨析。

## 1. 结论

**训练时的所有数据变换，在推理（预测/部署/serve）时必须完全复用**——插补用的统计量（均值、中位数）、归一化的参数（μ, σ, min, max）、类别编码的映射字典、特征选择的结果集、一切在训练阶段从数据中"学"到的参数，都不能在推理阶段重新计算。

这不是工程洁癖，而是**数学必然**：GBDT/树模型的特征空间在训练时冻结（树分裂点由训练数据决定），推理时如果预处理参数发生变化，输入到模型的就是一个"训练时从未见过的特征空间"，推理结果不可靠。

## 2. 为什么必须一致

### 2.1 树模型的特征空间是冻结的

XGBoost / LightGBM / CatBoost 在训练时构建的决策树，每个内部节点的分裂条件（如 `feature_3 <= 2.37`）是基于训练数据确定的。训练结束后：

- 分裂点不再改变
- 每个叶子节点的预测值不再改变
- 输入特征必须落在与训练时**相同的数值范围和编码空间**

如果推理时的归一化参数与训练时不同，同样的原始输入会被映射到不同的归一化值，从而"欺骗"树的分裂逻辑。例如：

```
训练时：feature_3 归一化参数 μ=10, σ=2 → 原始值 12 → 归一化 1.0
推理时：feature_3 归一化参数 μ=12, σ=3 → 原始值 12 → 归一化 0.0

树分裂点是 feature_3 <= 0.5 → 训练时走右子树，推理时走左子树
→ 预测结果翻转
```

这不是"小误差累积"的问题，而是**单条样本的预测路径可能完全改变** [INF]。

### 2.2 常见的训练/预测不一致错误

| # | 错误 | 后果 | 严重度 |
|---|------|------|--------|
| 1 | 推理时用**全局数据集**计算归一化参数 | 与训练时 CV 内的参数不同 | 高 |
| 2 | 推理时对**新类别**做新的 target encoding | 编码映射不在训练空间内 | 高 |
| 3 | 推理时**重新做特征选择**（如新的 variance threshold） | 特征子集不同 | 高 |
| 4 | 推理时用**训练数据的 mean** 填补缺失值，但训练时用的是 CV fold 内的 mean | 参数略有偏移 | 中 |
| 5 | 推理 pipeline 用 Python 重写而非序列化复用 | 隐式引入微小差异（浮点精度、处理顺序） | 中 |

来源：[Scikit-learn Pipeline best practices](https://scikit-learn.org/stable/modules/compose.html) [TB]

## 3. 大模型类比为什么不成立

### 3.1 类比的来源

"大模型训练用海量数据，推理时可以用少量新数据/不同分布的数据"——这是 LLM（如 GPT-4、Claude）的一个显式特性。但这个"兼容"能力的来源是：

1. **海量泛化语料**：训练数据覆盖极广的语言空间和知识空间
2. **参数化泛化**：数十亿~数千亿参数使模型具有强大的插值和外推能力
3. **冻结权重 + in-context learning**：推理时通过 prompt 适配新场景，无需改变模型权重

### 3.2 表格模型不具备这些条件

| 维度 | LLM | GBDT（表格模型） |
|------|-----|-----------------|
| 训练数据量 | 数万亿 token | 通常数百~数万 lot |
| 参数量 | 数十亿~数千亿 | 通常数千~数万棵树 |
| 泛化基础 | 语义空间泛化 | **特征空间冻结** |
| 特征漂移容忍 | 高（context 可适配） | **零容忍**（树分裂点硬编码） |
| 推理时适配 | in-context learning / prompting | 无（除非重训） |

**核心差异**：LLM 的"兼容"来自**泛化能力**（训练时见过足够多的变化，推理时遇到新变化仍能在训练空间内找到最近邻）。表格模型的特征空间在训练时完全冻结，不存在泛化余地——如果推理时的特征落在训练空间之外，模型就无能为力 [INF]。

### 3.3 一个更准确的类比

如果一定要类比，表格模型更像**规则引擎**或**决策树清单**——每条规则（树的分裂路径）都有明确的前提条件。改变输入的前提（预处理参数），规则的结论就失去意义。

或者用另一个类比：GBDT 更像**查表法**——训练时构建的树结构等价于一个从特征空间到预测值的查找表。推理时改变特征空间，相当于查一张不同的表。

### 3.4 结论

**不能用"大模型可以兼容"作为训练/预测不一致的理由。** 在表格模型领域，训练/预测一致性是硬约束，不是 best-practice——是 must-have。

来源：
- [Battaglia et al., "Relational inductive biases, deep learning, and graph networks", 2018](https://arxiv.org/abs/1806.01261) — 不同模型范式的归纳偏置差异 [INF]

## 4. 工程解法

### 4.1 Pipeline 序列化（消除 re-implementation skew）

**核心思路**：把整个预处理 pipeline（插补 → 编码 → 特征选择 → 模型）序列化为一个可加载的 artifact，推理时直接加载并 `predict()`，零人工 re-implementation。

| 序列化方案 | 格式 | 优势 | 劣势 |
|-----------|------|------|------|
| **Joblib / pickle** | Python 二进制 | scikit-learn 原生，最简单 | 依赖 Python 版本一致 |
| **PMML** | XML 标准格式 | 跨语言、跨平台 | 复杂 pipeline 支持有限 |
| **ONNX 整链路** | 二进制 + schema | **跨语言、跨平台、可审计、可优化推理** | 需额外转换步骤 |

#### ONNX 整链路（推荐）

ONNX（Open Neural Network Exchange）可以把**整个 scikit-learn pipeline（预处理 + 模型）**导出为单一 `.onnx` 文件：

```
训练时:
  Pipeline(StandardScaler → SimpleImputer → XGBClassifier) 
  → sklearn-onnx 转换 
  → model.onnx

推理时:
  onnxruntime.InferenceSession("model.onnx")
  → session.run(None, {"input": new_data})
  → 直接输出预测
```

**优势**：
- **单一文件**包含所有预处理参数和模型权重，消除 re-implementation skew
- **零 Python 依赖**推理（C++ / Java / C# runtime）
- **可审计**：ONNX schema 明确定义每个节点的操作和参数
- **推理优化**：ONNX Runtime 有 SIMD/GPU 加速

来源：
- [ONNX Runtime documentation](https://onnxruntime.ai/docs/)
- [sklearn-onnx — Convert scikit-learn pipelines to ONNX](https://onnx.ai/sklearn-onnx/) [TB]

### 4.2 Feature Store（统一特征定义）

Feature Store 是一个**集中式特征管理系统**，确保训练和推理使用**完全相同的特征定义和计算逻辑**：

```
Feature Store
├── Feature definitions (schema, transform logic)
├── Training-time serving (批量计算历史特征)
└── Inference-time serving (在线计算实时特征)
```

**核心保证**：训练和推理的特征来自**同一段代码**，只是执行模式不同（批量 vs 在线）。

常见实现：
- [Feast](https://docs.feast.dev/)（开源，适合中小规模）
- [Tecton](https://www.tecton.ai/)（商业，适合大规模在线服务）

来源：[Feast documentation](https://docs.feast.dev/) [TB]

### 4.3 Served-Feature 回灌训练

**问题**：即使训练和推理的特征计算逻辑"相同"，也可能因为时间差异产生 skews——训练数据用的是 T-30 天的计算逻辑，推理用的是 T-0 天的。

**解法**：从推理端收集"实际喂给模型的特征值"（served features），回灌到训练数据集中用于下一次训练。这样模型始终在最接近真实推理环境的特征分布上训练。

```
推理端: 记录每次预测的实际输入特征 → served-feature log
训练端: 从 served-feature log 取历史数据 → 下一次训练
```

来源：[Sculley et al., "Hidden Technical Debt in Machine Learning Systems", NeurIPS 2015](https://proceedings.neurips.cc/paper/2015/hash/86df7dcfd896fcaf267619f6e269c773-Abstract.html) [BP]

### 4.4 PSI 漂移检测（Population Stability Index）

即使训练/预测一致性做到了，**数据分布本身会随时间漂移**（sensor aging, chamber drift, product mix change）。PSI 是检测这种漂移的标准指标：

$$PSI = \sum_{i=1}^{n} (E_i - A_i) \cdot \ln\left(\frac{E_i}{A_i}\right)$$

其中 $E_i$ 是训练时第 i 个 bin 的期望比例，$A_i$ 是当前实际比例。

| PSI 范围 | 漂移程度 | 建议 |
|----------|---------|------|
| <0.1 | 无显著漂移 | 继续监控 |
| 0.1-0.25 | 中度漂移 | 调查原因，评估重训 |
| >0.25 | 显著漂移 | **触发重训** |

其他漂移检测方法：
- **KS 检验**：基于累积分布函数的差异
- **ADWIN**：自适应滑动窗口检测概念漂移
- **Page-Hinkley 检验**：检测均值突变的统计检验

来源：
- [Siddiqui, "PSI: Population Stability Index — A key metric for model monitoring"](https://www.listendata.com/2015/05/population-stability-index.html) [TB]
- [Bifet & Gavalda, "Learning from Time-Changing Data with Adaptive Windowing", SDM 2007](https://www.cs.upc.edu/~bifet/SDM07.pdf) — ADWIN

### 4.5 触发式重训

当漂移检测发现显著变化时，需要触发模型重训：

| 触发条件 | 策略 |
|---------|------|
| PSI > 0.25（单特征或全局） | 立即重训 |
| AUC-PR 下降超过阈值（如 5%） | 调查原因后重训 |
| 固定周期（如每月/每季度） | 定期重训（兜底策略） |
| 新产品/新工艺导入 | 主动重训 |

**重训注意事项**：
- 用最新数据重训时，确保训练数据覆盖足够的时间窗口（避免只用最近数据导致对历史工况失忆）[INF]
- 重训前后做 A/B 对比（旧模型 vs 新模型），确认新模型确实更优
- 保留旧模型作为 fallback

## 5. 与预处理文档的交叉引用

本文的工程解法是 [预处理文档](semiconductor_wafer_preprocessing.md) 2e 节的展开。预处理文档覆盖了"该做什么"（哪些预处理手法），本文覆盖"怎么确保训练和预测做的一样"。

关键交叉引用：

| 本文档章节 | 预处理文档对应 | 关系 |
|-----------|--------------|------|
| 4.1 Pipeline 序列化 | 2a-1~2a-5（所有表格特征工程） | 预处理手法需序列化为 pipeline artifact |
| 4.3 Served-Feature 回灌 | 2d-3 chamber 漂移, 2d-2 冻结值 | fab 特有的漂移源需要专项监控 |
| 4.4 PSI 漂移检测 | 2a-2 异常值, 2d-3 chamber 漂移 | 漂移检测是对预处理的持续保障 |
| 2.1 冻结的特征空间 | 2a-3 归一化参数, 2a-4 编码映射 | 归一化和编码的参数必须在训练时固定 |

## 6. 实践清单

以下是在半导体 wafer 级建模项目中确保训练/预测一致性的检查清单：

### 训练阶段
- [ ] 所有预处理封装为 `sklearn.pipeline.Pipeline`
- [ ] 归一化参数（μ, σ, min, max）从训练数据计算，不从验证/测试数据泄漏
- [ ] 类别编码的映射字典固定（新类别统一映射为 `unknown`）
- [ ] 特征选择结果固定（不随新数据改变）
- [ ] 缺失值插补策略固定（不随新数据重新计算插补值）

### 导出阶段
- [ ] Pipeline（预处理 + 模型）序列化为单一 artifact
  - 推荐：ONNX 格式（跨语言、零 Python 依赖）
  - 备选：Joblib（Python only）
- [ ] artifact 版本管理（model_v1.onnx, model_v2.onnx ...）
- [ ] artifact 元信息记录（训练数据范围、指标、时间戳）

### 部署阶段
- [ ] 推理代码直接加载 artifact，不重新实现任何预处理步骤
- [ ] 记录每次推理的实际输入特征（served-feature log）
- [ ] 设置 PSI/KS 漂移监控（特征级 + 模型输出级）

### 运维阶段
- [ ] 定期检查 PSI，>0.25 触发告警
- [ ] 定期对比训练/推理的特征分布
- [ ] 新产品/新工艺导入时主动重训
- [ ] 重训前后 A/B 对比

来源：[Sculley et al., "Hidden Technical Debt in ML Systems", NeurIPS 2015](https://proceedings.neurips.cc/paper/2015/hash/86df7dcfd896fcaf267619f6e269c773-Abstract.html) [BP]

## 7. 标注体系说明

| 标注 | 含义 |
|------|------|
| **[BP]** | Benchmark / 实证数据支撑 |
| **[TB]** | Tool best-practice / 行业实践 |
| **[INF]** | 基于领域知识的合理推断，未经实证验证 |
| **[DIV]** | 存在争议的观点，多个合理立场 |

## 8. 来源汇总

- [ONNX Runtime documentation](https://onnxruntime.ai/docs/)
- [sklearn-onnx — Convert scikit-learn pipelines to ONNX](https://onnx.ai/sklearn-onnx/)
- [Feast documentation](https://docs.feast.dev/)
- [Sculley et al., "Hidden Technical Debt in Machine Learning Systems", NeurIPS 2015](https://proceedings.neurips.cc/paper/2015/hash/86df7dcfd896fcaf267619f6e269c773-Abstract.html)
- [Siddiqui, "PSI: Population Stability Index"](https://www.listendata.com/2015/05/population-stability-index.html)
- [Bifet & Gavalda, "Learning from Time-Changing Data with Adaptive Windowing", SDM 2007](https://www.cs.upc.edu/~bifet/SDM07.pdf)
- [Scikit-learn Pipeline documentation](https://scikit-learn.org/stable/modules/compose.html)
- [预处理文档 — semiconductor_wafer_preprocessing.md](semiconductor_wafer_preprocessing.md)
- [Battaglia et al., "Relational inductive biases, deep learning, and graph networks", 2018](https://arxiv.org/abs/1806.01261)
