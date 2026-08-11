# 半导体 wafer 级建模 —— 数据预处理手法全集

> 本文系统整理半导体 wafer 级建模中所有常见的数据预处理手法，覆盖表格特征工程、wafer map
> 专有处理、不平衡处理、fab 数据质量、训练/预测一致性五大族。每项标注来源可信度，
> 并给出三条建模路线的决策树。

## 1. 半导体数据的类型

半导体建模涉及的数据类型远比传统表格数据复杂。按物理形态与采集方式分为七类：

| # | 数据类型 | 采集源 | 典型维度 | 示例 |
|---|---------|-------|---------|------|
| 1 | **静态工艺参数** | MES（recipe/chamber/lot/wafer ID） | 数十~数百列 | 温度设定值、压力设定值、气体流量 |
| 2 | **时序传感器信号** | 每步工艺的 inline sensor（RTPM, OES 等） | 每步数百点 × 多步 | etch 期间的 OES 光谱时间序列 |
| 3 | **计量值（metrology）** | 离线量测（CD, thickness, overlay 等） | 数十列/片 | 每片量测的线宽、膜厚、对准误差 |
| 4 | **Wafer map** | 缺陷扫描仪（KLA, Hitachi 等） | 2D 空间图像（die × die） | 颗粒缺陷、图案缺陷的 die 级空间分布 |
| 5 | **缺陷描述符** | 缺陷 review 系统 | 数十列/缺陷 | 缺陷尺寸、类别、坐标 |
| 6 | **设备状态日志** | FDC / equipment log | 变长文本/事件序列 | alarm 历史、maintenance 事件 |
| 7 | **上下文元数据** | lot/wafer/run-level 关联 | 数十列 | lot 优先级、产品类型、时间戳、操作员 |

来源：[Chien & Wang, "Semiconductor Manufacturing Data Analytics", 2020](https://ieeexplore.ieee.org/document/9142656/) [TB]

## 2. 表格特征工程（2a 族）

适用于第 1/3/7 类数据的列级处理，构成 GBDT 建模（yield/VM）的主力预处理。

### 2a-1 缺失值插补

| 手法 | 适用场景 | 半导体注意点 |
|------|---------|------------|
| **删除列**（>40% 缺失） | 高缺失率特征 | 传感器 dropout 常导致整列缺失，需先区分"物理无意义"与"传感器故障" [INF] |
| **删除行**（极少） | 样本极多且缺失随机 | 半导体样本稀缺，通常**不适用** |
| **均值/中位数插补** | MCAR 缺失，快速 baseline | 注意按 chamber/recipe 分组计算统计量，而非全局 [TB] |
| **kNN 插补** | 特征间相关性强 | 对 591 维 SECOM 类数据计算代价高；需先降维或特征选择 |
| **MICE（多重插补）** | MAR 缺失，需要不确定性估计 | 计算量大，适合离线分析，**不适合在线推理** |
| **In-painting**（模型预测缺失值） | 缺失值本身携带信息 | 可用已训练的 GBDT 反向预测缺失值，但需防循环依赖 [INF] |
| **模型内处理**（树模型默认方向） | 缺失率低（<10%） | XGBoost/LightGBM 原生支持；CatBoost 也支持。作为**兜底**而非首选 |

**缺失机制审计**（三件不能省之一）：删除前必须区分 MCAR / MAR / MNAR，因为半导体缺失往往是 MNAR（传感器在异常工况下才 dropout，缺失本身就是异常信号）[TB]。

来源：
- [van Buuren, "Flexible Imputation of Missing Data", 2018](https://stefvanbuuren.name/fids/) — MICE 理论
- [SECOM 原始论文对缺失值的讨论](https://archive.ics.uci.edu/dataset/247/secom)

### 2a-2 异常值检测与处理

| 手法 | 原理 | 半导体适用度 |
|------|------|------------|
| **Z-score**（\|z\|>3） | 均值±3σ | 适合正态分布的计量值（CD、thickness） |
| **IQR**（Q1-1.5IQR, Q3+1.5IQR） | 四分位距 | 对偏态分布更鲁棒 [BP] |
| **MAD**（Median Absolute Deviation） | 中位数绝对偏差 | 对极端偏态和重尾分布最鲁棒 [BP] |
| **SPC WECO/Nelson 规则** | 控制图规则（趋势、连续同侧等） | **半导体专属**——直接沿用 SPC 体系 [TB] |
| **工程阈值** | 领域专家设定物理上下限 | 工艺窗口外的点一定异常（如温度超 500°C）[TB] |

**注意**：异常值处理不应无脑删除——半导体工艺中的"异常"值可能是真实的 out-of-control 事件（即正样本），删除它等于丢掉最有价值的信息。应先标记，结合 label 决定是否剔除 [INF]。

来源：
- [Montgomery, "Statistical Quality Control", 7th ed.](https://www.wiley.com/en-us/Statistical+Quality+Control%3A+Applied+Statistical+Methods) — SPC 规则体系

### 2a-3 归一化/标准化

| 手法 | 公式 | 适用场景 |
|------|------|---------|
| **Min-max** | (x - min) / (max - min) | 需要严格有界输出（如 NN 输入层） |
| **Z-score** | (x - μ) / σ | 大多数线性模型和距离模型 |
| **Robust scaler** | (x - median) / IQR | 有异常值时比 z-score 稳健 [BP] |
| **Quantile transform** | 映射到均匀/正态分布 | 非线性变换，对偏态分布效果好 |
| **MaxAbs** | x / \|max(x)\| | 已中心化在零附近的数据 |
| **逐 wafer 归一化** | per-wafer z-score | 同一 fab 不同 wafer 间量纲漂移时的处理 [TB] |

**GBDT 不需要归一化**——树模型对特征量纲不敏感。但如果 pipeline 中包含需要归一化的步骤（如 kNN 插补、下游 NN），则需统一处理。更重要的是：**训练和推理必须用同一归一化参数**（见 [一致性文档](semiconductor_train_serve_consistency.md)）[INF]。

### 2a-4 类别特征编码

| 手法 | 原理 | 半导体注意点 |
|------|------|------------|
| **One-hot** | 二值展开 | 低基数可用；chamber ID（可能 10-50 个取值）会产生稀疏高维，树模型效率下降 |
| **Label encoding** | 整数映射 | 仅用于有序类别（如 priority_level），**不适用于无序类别** [INF] |
| **Target encoding** | 用目标变量的条件均值替代 | 高基数类别效果好；**必须在 CV 内部做，否则泄漏目标信息** [BP] |
| **CatBoost ordered encoding** | 线上累计 target 均值 | 天然抗目标泄漏，CatBoost 原生支持 [BP] |
| **GLMM encoding** | 广义线性混合模型的 posterior 均值 | 比 target encoding 更正则化，适合小样本 [BP] |

来源：
- [CatBoost ordered target encoding](https://catboost.ai/en/docs/concepts/algorithm-main-stages_cat-to-number)
- [Micci-Barreca, "A Preprocessing Scheme for High-Cardinality Categorical Attributes in Classification and Prediction Problems", 2001](https://dl.acm.org/doi/10.1145/507534.507538) — target encoding 原理

### 2a-5 特征选择

| 手法 | 类型 | 半导体适用度 |
|------|------|------------|
| **方差过滤**（variance threshold） | 过滤法 | 剔除常量列（冻结传感器），fast pre-filter |
| **相关性过滤**（|r|>0.95 剔其一） | 过滤法 | 共线性不致命（树模型不敏感），但可减少冗余 [INF] |
| **互信息（MI）** | 过滤法 | 捕捉非线性关系，推荐用于初筛 [BP] |
| **mRMR**（最小冗余最大相关） | 过滤法 | 平衡相关与冗余，适合高维初筛 |
| **L1 正则化**（Lasso） | 嵌入法 | 线性模型特征选择，可用于 GBDT 预筛 |
| **RFE（递归特征消除）** | 包装法 | 精度高但计算量大，适合特征数 <100 |
| **树特征重要性**（gain/SHAP） | 嵌入法 | **最实用**——训练一次 GBDT 后按 importance 剔除低贡献特征 [TB] |
| **PLS-DA** | 嵌入法 | 化学计量学传统方法，适合光谱类数据 |

来源：
- [Lundberg et al., "From Local Explanations to Global Understanding with Explainable AI for Trees", Nature BME 2020](https://www.nature.com/articles/s41551-019-0308-3)

### 2a-6 时序轨迹特征提取

适用于第 2 类数据（每步工艺的 inline sensor 时间序列），将其从变长时序转化为定长特征向量。

| 手法 | 描述 | 复杂度 |
|------|------|--------|
| **统计摘要**（mean/std/min/max/slope/kurtosis） | 最常用 baseline | 低 |
| **tsfresh** | 自动提取数百个时序特征（线性和非线性） | 中（自动化，但特征爆炸需二次选择） |
| **模式匹配**（与"黄金轨迹"的 DTW 距离） | 与标准工艺模板的距离作为特征 | 中（需定义参考轨迹） |
| **分段摘要** | 按工艺步骤（ramp/stable/purge）分段提取统计量 | 低（需 step 的时间标记） |
| **FFT / 小波变换** | 频域特征（周期性异常） | 中 |
| **MPCA（多向主成分分析）** | batch × time × variable 三维 PCA | 高，化工过程分析传统方法 |
| **CAE（卷积自编码器）** | DL 自动编码降维 | 高（需训练 CAE） |
| **TSAK（时间序列注意力核）** | 注意力机制提取判别性时间模式 | 高 |

来源：
- [tsfresh documentation](https://tsfresh.readthedocs.io/) [TB]
- [Kadlec et al., "Data-driven Soft Sensors in the Process Industry", Computers & Chemical Engineering, 2009](https://doi.org/10.1016/j.compchemeng.2008.07.009) — VM 轨迹特征综述

### 2a-7 窗口聚合与时间对齐

| 手法 | 描述 | 适用场景 |
|------|------|---------|
| **Step 分段聚合** | 按工艺步骤分段取 mean/std | 每步工艺信号转化为固定维度 |
| **DTW 对齐** | 动态时间规整消除时序长度差异 | 不同 run 的同步骤信号长度不一致时 |
| **Fixed-length sliding window** | 固定窗口滑过信号，每窗口取特征 | 需要捕捉局部模式时 |

## 3. Wafer Map 专有处理（2b 族）

适用于第 4 类数据（die 级空间分布），是 CNN 的主力输入，也可转化为手工空间特征供 GBDT 使用。

### 2b-1 空间平滑

| 手法 | 原理 |
|------|------|
| **中值滤波** | 3×3 或 5×5 窗口中值替代，去椒盐噪声 |
| **均值滤波** | 高斯核平滑 |
| **DBSCAN 聚类平滑** | 将空间上接近的同类缺陷归为同一 cluster |

### 2b-2 区域密度特征

将 wafer map 划分为 9 个区域（3×3 grid），加上 4 个边缘区域，提取每个区域的缺陷密度：

```
        ┌───┬───┬───┐
        │ T │ TC│ TR│   Top, Top-Center, Top-Right
        ├───┼───┼───┤
        │ L │ C │ R │   Left, Center, Right
        ├───┼───┼───┤
        │ BL│ BC│ BR│   Bottom-Left, Bottom-Center, Bottom-Right
        └───┴───┴───┘
```

加上 Top-Edge, Bottom-Edge, Left-Edge, Right-Edge 四个边缘带的密度特征，共 **13 维空间特征** [BP]。

### 2b-3 形态学特征（连通域分析 + Radon 变换）

| 手法 | 描述 | 特征数 |
|------|------|--------|
| **连通域分析** | 每个缺陷 cluster 的面积/周长/质心/离心率/方向 | ~15/cluster |
| **Radon 变换** | 多角度投影检测线状/弧状缺陷模式 | ~44 维 |

两项合计可提取 **~59 维形态学特征**，将 wafer map 转化为 GBDT 可用的固定长度特征向量 [BP]。

来源：[Netsanet et al., "Wafer Defect Map Classification Using Deep Learning", 2021](https://www.mdpi.com/2079-9292/10/3/294)

### 2b-4 Resize（64×64 甜点尺寸）

CNN 输入标准化：将 wafer map resize 到固定尺寸（常见 64×64 或 128×128），保证网络输入维度一致。过大（256×256）导致计算量骤增，过小（32×32）丢失空间细节 [INF]。

### 2b-5 Edge Die 处理

wafer 边缘的 die 为非完整 die（partial die），其缺陷率与中心 die 系统性不同：

- **Edge exclusion**：训练时排除边缘 N 排 die（常见 2-3 排）[TB]
- **Edge flag**：保留边缘 die 但增加一列 `is_edge` 特征

### 2b-6 数据增强

Wafer map 具有旋转和翻转不变性（缺陷模式不因 wafer 朝向而改变）：

| 增强手法 | 描述 |
|---------|------|
| **90°/180°/270° 旋转** | 扩大 4× 训练集 |
| **水平/垂直翻转** | 额外 2× |
| **组合** | 旋转+翻转，共 8× 增强 |

来源：[Nakazawa & Kulkarni, "Wafer Map Defect Pattern Classification and Image Retrieval Using Convolutional Neural Network", 2018](https://ieeexplore.ieee.org/document/8420631/)

## 4. 不平衡处理（2c 族）

半导体缺陷率极低（0.1%-6.6%），不平衡处理是几乎所有半导体分类任务的必经环节。

### 4a 过采样（需慎用）

| 手法 | 原理 | 半导体注意点 |
|------|------|------------|
| **SMOTE** | 在少数类样本间插值生成新样本 | **SECOM 上应弃用**——591 维高维空间中 SMOTE 插值生成的合成样本信噪比极低，可能引入噪声 [INF] |
| **ADASYN** | 按学习难度加权生成 | 同上，高维下效果不稳定 |
| **Borderline-SMOTE** | 仅在决策边界附近生成 | 略优于 SMOTE，但仍受高维诅咒影响 |
| **KM-SMOTE** | 用 K-Means 聚类后 SMOTE | 聚类质量决定效果，推荐 |
| **SMOTEENN** | SMOTE + ENN 清洗 | 生成后清洗离群点，比纯 SMOTE 稍好 |

### 4b 代价敏感学习（推荐）

| 手法 | 原理 |
|------|------|
| **Class weights** | 损失函数中按类别频率倒数加权 |
| **Cost-sensitive learning** | 自定义代价矩阵（误杀 good wafer 的代价 vs 漏检 bad wafer 的代价） |
| **Focal loss** | 对"易分类"样本降权，聚焦难样本 [BP] |

### 4c 采样策略

| 手法 | 原理 |
|------|------|
| **Stratified split** | 保持训练/验证中各类比例 |
| **Under-sampling majority** | 随机或智能（Tomek links / ENN）删除多数类 |

### 4d 不平衡评估指标

| 指标 | 用途 |
|------|------|
| **Geometric Mean（GM）** | 平衡 sensitivity 与 specificity 的单一指标 |
| **AUC-PR** | 对极不平衡远优于 AUC-ROC [BP] |
| **Recall@Capacity** | 在允许的 false alarm 率下的 recall（工程实用指标） |
| **Per-class F1** | 避免被多数类 accuracy 遮蔽 |

来源：
- [Saito & Rehmsmeier, "The Precision-Recall Plot Is More Informative than the ROC Plot", 2015](https://doi.org/10.1371/journal.pone.0118432) [BP]
- [Lin et al., "Focal Loss for Dense Object Detection", ICCV 2017](https://arxiv.org/abs/1708.02002) [BP]

## 5. Fab 数据质量（2d 族）

半导体制造特有的数据质量问题，往往比传统 ML 的数据清洗更复杂。

| # | 问题 | 描述 | 处理方式 | 标注 |
|---|------|------|---------|------|
| 1 | **Sensor dropout** | 传感器失效导致整列/整段时间无读数 | 区分物理无信号 vs 设备故障；前者保留缺失标记，后者用相邻 chamber 插补 | [TB] |
| 2 | **冻结值（frozen/stuck-at）** | 传感器读数卡在固定值 | 统计检测：连续 N 个相同值 + 超出正常波动范围 → 标记为异常 | [INF] |
| 3 | **Chamber 匹配漂移** | 同一 chamber 经维护后 baseline 偏移 | 分 chamber 计算漂移系数，或在模型中加入 chamber + time 交互项 | [TB] |
| 4 | **FWE（首片效应）** | 每批第一片/前几片与后续片系统性不同 | 增加一列 `is_first_wafer` 特征；或剔除前 N 片 | [TB] |
| 5 | **Slot tracking** | 同一 lot 在不同 chamber 不同 slot 位置可能有位置效应 | 增加 slot ID 特征；或做 slot 位置归一化 | [INF] |
| 6 | **GroupKFold 按 lot 分组防泄漏** | 同一 lot 的 wafer 在训练和验证中不应同时出现 | **按 lot 分组 CV，否则精度高估约 38%** [BP] |
| 7 | **时间戳对齐** | 多步工艺的传感器时间轴需与 MES 的 wafer-in/out 时间对齐 | 用 lot/wafer ID 做 join key；检查时间戳是否有 gap 或 overlap | [TB] |
| 8 | **特征顺序泄漏** | 包含"未来"信息（如下游工序的测量值）出现在上游工序预测模型的特征中 | 审计特征列表的物理含义，严格按工艺流方向限定特征集 | [TB] |

**GroupKFold 防泄漏详解**：在 wafer 级建模中，同一 lot 的 wafer 共享大量上下文（同 chamber、同 recipe、同操作员），如果同一 lot 的 wafer 同时出现在训练集和验证集中，模型会"记住"lot 级特征而非学到工艺特征。SECOM 数据集的实验表明，标准 KFold vs GroupKFold（按 lot 分组）的精度差异可达 **38%**（0.925 vs 0.671），前者严重高估 [BP]。

来源：
- [Saabas, "SECOM classification" — GroupKFold vs KFold 对比](https://github.com/saabsaab/secom)
- [Chien et al., "A Data Mining Approach for Semiconductor Manufacturing", 2021](https://doi.org/10.1109/TSMC.2021.3055796) — fab 数据质量综述 [TB]

## 6. 训练/预测一致性（2e 族）

> 详细内容见 [一致性文档](semiconductor_train_serve_consistency.md)。以下为摘要。

训练时的所有数据变换（插补统计量、归一化参数、编码映射、特征选择结果）在推理时必须**完全复用**，不能重新计算。工程解法包括：ONNX 整链路序列化、feature store、served-feature 回灌、PSI 漂移监控、触发式重训。

**GBDT 不存在大模型式的"兼容"**——树分裂点在训练时冻结，特征 schema 漂移直接导致推理失效（详见一致性文档第 2 节）。

## 7. 三条建模路线决策树

根据数据类型和建模目标，预处理路线分为三条：

```
                    数据类型是什么？
                         │
              ┌──────────┼──────────┐
              │          │          │
         2D 空间图像    表格/时序特征   多步工艺时序
        （wafer map）  （SECOM 型）  （FDC/VM）
              │          │          │
              ▼          ▼          ▼
        ┌──────────┐ ┌──────────┐ ┌──────────┐
        │ CNN 路线 │ │ GBDT 路线│ │ 时序路线 │
        └──────────┘ └──────────┘ └──────────┘
              │          │          │
              ▼          ▼          ▼
      必用: 2b-1~6    必用: 2a-1~6   必用: 2a-6
      可选: 2c       必用: 2c       可选: 2a-7
      可选: 2b-4     必用: 2d       可选: 2c
                   可选: 2e       可选: 2d
                                可选: 2e
              │          │          │
              └──────────┼──────────┘
                         ▼
              ┌──────────────────────┐
              │ 三件任何路线都不能省: │
              │ ① 按 lot 分组 CV     │
              │ ② 缺失机制审计       │
              │ ③ GM/AUC-PR 评估    │
              └──────────────────────┘
```

### 路线详情

| 路线 | 目标模型 | 必选预处理 | 可选预处理 | 典型场景 |
|------|---------|-----------|-----------|---------|
| **A：CNN（wafer map）** | ResNet/EfficientNet | 2b-1 空间平滑, 2b-2 区域密度, 2b-3 形态学（如需 GBDT 辅助）, 2b-5 edge die, 2b-4 resize | 2b-6 数据增强, 2c 不平衡处理 | WM-811K 缺陷模式分类 |
| **B：GBDT（表格特征向量）** | XGBoost/LightGBM/CatBoost | 2a-1 插补, 2a-2 异常值, 2a-4 编码, 2a-5 特征选择, 2c 不平衡处理, 2d fab 质量 | 2a-3 归一化（通常不需要）, 2a-6 轨迹特征（如有信号）, 2e 一致性 | SECOM, yield prediction |
| **C：时序（FDC/VM）** | LSTM/Transformer 或 GBDT + 轨迹特征 | 2a-6 时序轨迹提取 | 2a-7 窗口聚合, 2c 不平衡, 2d fab 质量, 2e 一致性 | VM（单 wafer 多步传感器信号） |

## 8. 三件任何路线都不能省

无论选择哪条建模路线，以下三件事是半导体数据的硬性要求：

### ① 按 lot 分组的时间感知 CV

**理由**：同一 lot 的 wafer 共享 chamber/recipe/operator 等上下文。标准 KFold 会让同 lot 样本同时出现在训练和验证中，导致精度高估约 38%（SECOM 实证）。必须用 `GroupKFold`（按 lot 分组）或严格的时间序切分（train 在前、test 在后）。

**实现**：`sklearn.model_selection.GroupKFold`，`groups` 设为 lot ID。

### ② 缺失机制审计

**理由**：半导体数据缺失通常不是随机的——传感器在异常工况下更易 dropout（MNAR）。如果简单用均值插补，相当于把"异常信号"平滑掉，等于丢掉了最有价值的正样本信息。

**操作**：对每个高缺失率特征，做缺失与 label 的交叉分析。如果缺失与正样本（fail）显著相关，则缺失本身就是特征——应创建一列 `is_missing` 标记，而非盲目插补。

### ③ GM/AUC-PR 评估

**理由**：半导体缺陷率极低（0.1%-6.6%），accuracy 指标完全无意义（全部预测 pass 也能有 93%+ accuracy）。必须用不平衡敏感指标。

**推荐**：
- **Geometric Mean（GM）**：sqrt(sensitivity × specificity)，单一指标平衡两类
- **AUC-PR**：对极不平衡远优于 AUC-ROC
- **Recall@Capacity**：在可接受的 false alarm 率（如 5%）下的 recall，最贴近工程实际

## 9. 必选/可选标记汇总表

以下表格汇总所有预处理项的优先级标记。标记体系：
- **必选**：该路线的核心预处理，省略会导致模型失效或严重高估
- **推荐**：显著提升模型性能，强烈建议
- **可选**：视数据情况决定
- **不推荐**：存在已知问题，特定场景外应避免

### 路线 B（GBDT 表格特征向量）必选/可选表

| 预处理项 | 优先级 | 理由 |
|---------|--------|------|
| 2a-1 缺失插补（均值/kNN/model） | **必选** | 高维数据缺失率可能 >40%，需处理 |
| 2a-1 缺失机制审计（创建 is_missing 列） | **必选** | MNAR 审计，三件不能省之一 |
| 2a-2 异常值处理（IQR/MAD/工程阈值） | **推荐** | 传感器异常值应标记而非无脑删除 |
| 2a-3 归一化 | **不推荐** | GBDT 不需要，除非 pipeline 中有 kNN 等步骤 |
| 2a-4 类别编码（target/CatBoost ordered） | **必选** | 高基数类别特征必须有编码策略 |
| 2a-5 特征选择（树 importance/SHAP） | **推荐** | 591 维需降维，减少过拟合和计算量 |
| 2a-6 时序轨迹提取（如有信号数据） | **推荐** | VM 场景必选，yield prediction 视情况 |
| 2c 不平衡处理（class weights / focal loss） | **必选** | 缺陷率低，不平衡是常态 |
| 2c 过采样（SMOTE 族） | **不推荐** | 高维下信噪比低 |
| 2d-6 GroupKFold 按 lot 分组 | **必选** | 防泄漏，三件不能省之一 |
| 2d fab 数据质量审计（全部 9 项） | **必选** | sensor dropout/frozen/泄漏等必须处理 |
| 2e 训练/预测一致性 | **必选** | pipeline 序列化 + PSI 监控 |

来源：各项来源见对应小节。

## 10. 标注体系说明

| 标注 | 含义 |
|------|------|
| **[BP]** | Benchmark / 实证数据支撑 |
| **[TB]** | Tool best-practice / 行业实践 |
| **[INF]** | 基于领域知识的合理推断，未经实证验证 |
| **[DIV]** | 存在争议的观点，多个合理立场 |

## 11. 来源汇总

- [UCI SECOM Dataset](https://archive.ics.uci.edu/dataset/247/secom)
- [van Buuren, "Flexible Imputation of Missing Data", 2018](https://stefvanbuuren.name/fids/)
- [Montgomery, "Statistical Quality Control", 7th ed.](https://www.wiley.com/en-us/Statistical+Quality+Control)
- [CatBoost ordered target encoding](https://catboost.ai/en/docs/concepts/algorithm-main-stages_cat-to-number)
- [Micci-Barreca, "A Preprocessing Scheme for High-Cardinality Categorical Attributes", 2001](https://dl.acm.org/doi/10.1145/507534.507538)
- [Lundberg et al., "From Local Explanations to Global Understanding with Explainable AI for Trees", 2020](https://www.nature.com/articles/s41551-019-0308-3)
- [tsfresh documentation](https://tsfresh.readthedocs.io/)
- [Kadlec et al., "Data-driven Soft Sensors in the Process Industry", 2009](https://doi.org/10.1016/j.compchemeng.2008.07.009)
- [Netsanet et al., "Wafer Defect Map Classification Using Deep Learning", 2021](https://www.mdpi.com/2079-9292/10/3/294)
- [Nakazawa & Kulkarni, "Wafer Map Defect Pattern Classification", 2018](https://ieeexplore.ieee.org/document/8420631/)
- [Saito & Rehmsmeier, "The Precision-Recall Plot Is More Informative than the ROC Plot", 2015](https://doi.org/10.1371/journal.pone.0118432)
- [Lin et al., "Focal Loss for Dense Object Detection", ICCV 2017](https://arxiv.org/abs/1708.02002)
- [Saabas, "SECOM classification — GroupKFold vs KFold"](https://github.com/saabsaab/secom)
- [Chien & Wang, "Semiconductor Manufacturing Data Analytics", 2020](https://ieeexplore.ieee.org/document/9142656/)
- [训练/预测一致性文档](semiconductor_train_serve_consistency.md)
