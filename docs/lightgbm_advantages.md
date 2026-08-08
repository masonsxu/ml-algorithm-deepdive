# LightGBM —— 优势与设计选择

> LightGBM（Light Gradient Boosting Machine）是微软推出的梯度提升框架，
> 专为**速度与内存效率**而设计，尤其在大型数据集上表现出色。本文整理了
> 使 LightGBM 区别于经典 XGBoost 的一系列设计决策。

## 1. LightGBM 为什么更快？

**基于直方图的分箱（Histogram-based binning）**
LightGBM 并不在每次分裂时对所有特征排序并扫描全部取值（“pre-sorted”），
而是把连续特征分桶到离散的箱子中并构建直方图。这极大减少了候选分裂点
数量与每次分裂的成本。

**GOSS —— 基于梯度的单侧采样（Gradient-based One-Side Sampling）**
每一轮迭代中，LightGBM 保留*大梯度*样本（对损失的贡献最大），并对
*小梯度*样本按比例随机子采样，同时做权重修正。这样能在精度损失极小的
前提下大幅缩减训练样本规模。

**EFB —— 互斥特征捆绑（Exclusive Feature Bundling）**
将（几乎）互斥的特征 —— 即其非零取值不会同时出现的特征 —— 捆绑成一个
特征，从而削减有效特征数量。

## 2. 类别特征支持

LightGBM 原生处理类别特征的方式：

- 对类别特征做 **EFB 式**合并，
- 在类别取值上做 **one-vs-all（Fisher）或 two-vs-two** 分裂查找，
  避免独热编码产生的二分裂爆炸问题。

这是非常实用的一大优势：训练前无需手动做编码处理。

## 3. 逐叶（最优优先）生长

LightGBM 采用**逐叶生长（每次生长使损失下降最多者）**，这与 XGBoost 的按层
生长相反。逐叶可以长出更深、更不对称的树，通常更有效，但**必须谨慎设置
`num_leaves` / `min_data_in_leaf`** 以避免过拟合。

| 指标 | LightGBM |
| --- | --- |
| 树生长方式 | 逐叶（best-first） |
| 分裂查找 | 基于直方图 |
| 采样 | GOSS（基于梯度的单侧采样） |
| 类别特征支持 | 原生 |
| 典型优点 | 收敛更快、内存更省 |

## 4. 什么时候该选 LightGBM

- 大数据集（约 >1 万 ~10 万行），对训练速度与内存敏感。
- 特征中含有高基数的类别变量。
- 希望有个快速、可迭代的实验流程时。

## 5. 延伸阅读

- [LightGBM GitHub 仓库](https://github.com/microsoft/LightGBM)
- [LightGBM 官方文档](https://lightgbm.readthedocs.io/)

<!-- TODO: 使用基准测试 notebook 补充实测对比。 -->