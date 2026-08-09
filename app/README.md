# 晶圆良率模型推理平台

将 `notebooks/wafer_yield/` 训练的模型项目化为可视化推理平台：选择模型 → 查看特征与
返回示例 → 加载探针数据批量预测老化良率 → 预测结果可视化。

模型文件位于仓库根 `models/`，平台元信息登记在 `backend/app/registry/models.yaml`。
特征工程（空间邻域 / 离群偏移）复刻自 notebook 内联实现，保持与训练口径一致。

## 架构

- **后端** `backend/`：FastAPI，加载 `.pkl` 模型、复现特征工程、推理、返回可视化数据。
- **前端** `frontend/`：React + Vite + TypeScript + Tailwind + react-plotly.js。

## 开发模式（前后端分离）

```bash
# 终端 1：后端（仓库根目录执行）
uv run uvicorn app.main:app --reload --port 8000 --app-dir app/backend

# 终端 2：前端（dev server 自动代理 /api → 8000）
cd app/frontend && bun run dev
```

前端开在 http://localhost:5173 ，API 文档在 http://localhost:8000/docs 。

## 生产模式（前端构建后由后端托管）

```bash
cd app/frontend && bun run build      # 产物输出到 app/frontend/dist
uv run uvicorn app.main:app --port 8000 --app-dir app/backend   # 访问 http://localhost:8000
```

`main.py` 检测到 `frontend/dist` 存在时会自动挂载为根路径静态资源。

## API 一览

| 方法 | 路径 | 说明 |
| ---- | ---- | ---- |
| GET | `/api/models` | 模型列表 |
| GET | `/api/models/{id}` | 模型详情（特征分组 / 重要性 / 输入列 / 返回示例） |
| GET | `/api/samples` | 内置示例数据列表 |
| POST | `/api/models/{id}/predict` | 预测，表单字段 `sample` 或 `file`，可选 `threshold` |

## 内置示例

`backend/samples/` 由 `datasets/wafer_probe/probe_combine.csv` 派生：

- `wafer_demo`：全量 333 Die / 23 Wafer（spatial、offset 特征完整有效）。
- `wafer_batch3`：3 Wafer 小批量。

## 新增模型

1. 把训练产物（`{features, target, model}` 的 `.pkl`）放入仓库根 `models/`。
2. 在 `backend/app/registry/models.yaml` 追加一条：`id` / `path` / `framework` /
   `target` / `description` / `output_example`。
3. 后端自动按特征名后缀（`_spatial` / `_offset`）判断并复现特征工程，无需改代码。
