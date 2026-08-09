# 数据集

本目录存放实验用数据集与说明。当前纳入版本控制的真实数据：`dry_bean/dry_bean.csv`。

## 数据集规范

- 真实数据入 git 前必须在此登记（描述、license、来源）。
- 数据以静态 CSV 形式入库，notebook 内 `pd.read_csv("datasets/xxx.csv")` 离线读取，
  不依赖任何运行时联网下载（`sklearn.fetch_*` 一律不用）。
- 处理/清洗后的版本放在本地 `datasets/` 目录；提交前确认 license 允许分发。

## 数据集表

| 数据集 | 任务 | 来源 | License | 说明 |
| ------- | ---- | ------ | ------- | ----- |
| Dry Bean（`dry_bean/dry_bean.csv`） | 多分类（7 种干豆） | [UCI ML Repository #602](https://archive.ics.uci.edu/dataset/602/dry+bean+dataset) | CC BY 4.0 | 13611 行 × 17 列（16 形态学特征 + `Class`）；7 类：BARBUNYA / BOMBAY / CALI / DERMASON / HOROZ / SEKER / SIRA；最大类 DERMASON 3546，最小类 BOMBAY 522（6.8×，中度不平衡）；无缺失值 |
| Forest Cover Type（`covertype/covtype.data`） | 多分类（7 种森林覆盖） | [UCI #31](https://archive.ics.uci.edu/dataset/31/covertype) | unlimited reuse（保留版权声明） | 581012 行 × 55 列（10 连续 + 4 `Wilderness_Area` + 40 `Soil_Type` 二值 + `Cover_Type`）；7 类极度不平衡 max/min=103×（最小类 Cottonwood/Willow 2747）；无缺失；原始 `.data` 无表头 |

### Dry Bean

- **特征**：16 个数值形态学特征 —— `Area`、`Perimeter`、`MajorAxisLength`、
  `MinorAxisLength`、`AspectRation`、`Eccentricity`、`ConvexArea`、`EquivDiameter`、
  `Extent`、`Solidity`、`roundness`、`Compactness`、`ShapeFactor1-4`。
- **目标**：`Class`（7 类干豆品种）。
- **量纲**：特征量纲跨度大（`Area` ~53000 vs `Compactness` ~0.8），树模型对单调变换不敏感、无需标准化，但 EDA 阶段需留意。
- **生成方式**：由 UCI 原始 `Dry_Bean_Dataset.xlsx` 经 `pandas.read_excel` 转为 CSV（无内容改动）。

### Forest Cover Type

- **特征**：54 维 = 10 连续定量（`Elevation` / `Aspect` / `Slope` / 3× `Hillshade` / 4× `Distance`）+ 4 个二值 `Wilderness_Area1-4` + 40 个二值 `Soil_Type1-40`。
- **目标**：`Cover_Type`（1–7：Spruce/Fir、Lodgepole Pine、Ponderosa Pine、Cottonwood/Willow、Aspen、Douglas-fir、Krummholz）。
- **文件**：`covtype.data`（**无表头 CSV**，读取时 `pd.read_csv(path, header=None, names=COLUMNS)`）+ `covtype.info`（列定义文档）。
- **不平衡**：max/min ≈ 103×，少数类仅 0.47%。
