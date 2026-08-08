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
| 晶圆探针+老化电性测试（`wafer_probe/`） | 分类（探针参数 → 老化 pass/fail） | [SparrowChang/Machine-learning-project](https://github.com/SparrowChang/Machine-learning-project)（`Datasets/` 下的 `XGBoost_probe_postbi_combine.csv` 与 `test_limits.csv`） | 仓库未声明 License | 333 Die × 226 列（`WaferID/X/Y` + 102 `PROBE_TEST_*` + 120 `BI_TEST_*`）覆盖 23 片 Wafer；`test_limits.csv` 提供 634 个参数的规格上下限，用于派生 pass/fail 标签 |

### Wafer 探针 → 老化电性数据

- **文件**：`wafer_probe/probe_combine.csv`（223 个测试参数 + 坐标）、`wafer_probe/test_limits.csv`（参数规格限）。
- **下载**：`uv run python scripts/download_wafer_data.py`（自动下载 + SHA256 校验）。
- **结构**：每行一个 Die，`X/Y` 为晶圆内坐标；`PROBE_TEST_*` 为探针（量产前）参数，`BI_TEST_*` 为老化（量产后）参数——对应晶圆测试「探针（量产前）→老化（量产后）」的双阶段结构。
- **任务**：用探针参数预测某老化参数的 pass/fail（良率判断），目标列由 EDA 阶段按规格限自动挑选。

## 快速开始

1. 下载你的数据集。
2. 将文件放入 `datasets/`。
3. 在 notebooks 中通过 `../datasets/your_file.csv` 引用。