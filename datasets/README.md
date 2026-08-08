# 数据集

本目录用于描述实验中使用的数据集。真实数据文件**已被 git 忽略**
（参见 `.gitignore`）—— 这里只存放说明文档。

## 数据集规范

- 原始数据一律不进入版本控制。
- 每个数据集都要记录描述、许可证与下载链接。
- 处理/清洗后的版本放在本地 `datasets/` 目录，而非 git 中。

## 数据集表（模板）

| 数据集 | 任务 | 来源 | License | 说明 |
| ------- | ---- | ------ | ------- | ----- |
| Medical Cost Personal（`insurance.csv`） | 回归（目标：`charges`） | [stedy/Machine-Learning-with-R-datasets](https://github.com/stedy/Machine-Learning-with-R-datasets) | | 1338 行 × 7 列；类别列：`sex`、`smoker`、`region` |

## 快速开始

1. 下载你的数据集。
2. 将文件放入 `datasets/`。
3. 在 notebooks 中通过 `../datasets/your_file.csv` 引用。