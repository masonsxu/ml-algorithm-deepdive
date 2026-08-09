"""晶圆良率模型推理平台 —— FastAPI 入口。

启动（仓库根目录）:
    uv run uvicorn app.main:app --reload --port 8000 --app-dir app/backend
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .core.predictor import feature_importance, run_prediction
from .core.registry import get_bundle, get_model_detail, list_models, repo_root
from .schemas import ModelDetail, ModelSummary, PredictResponse

SAMPLES_DIR = Path(__file__).resolve().parent.parent / "samples"

app = FastAPI(
    title="晶圆良率模型推理平台",
    description="加载 XGBoost / LightGBM 模型，对探针参数批量预测老化良率并返回可视化数据。",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health():
    return {"status": "ok", "repo_root": str(repo_root())}


@app.get("/api/models", response_model=list[ModelSummary])
def api_list_models():
    return list_models()


@app.get("/api/models/{model_id}", response_model=ModelDetail)
def api_model_detail(model_id: str):
    try:
        return get_model_detail(model_id)
    except KeyError:
        raise HTTPException(404, f"模型不存在: {model_id}")


@app.get("/api/samples")
def api_list_samples():
    if not SAMPLES_DIR.is_dir():
        return []
    return [
        {"name": f.stem, "filename": f.name, "size": f.stat().st_size}
        for f in sorted(SAMPLES_DIR.glob("*.csv"))
    ]


@app.get("/api/samples/{name}")
def api_get_sample(name: str):
    path = SAMPLES_DIR / f"{name}.csv"
    if not path.exists():
        raise HTTPException(404, f"示例不存在: {name}")
    return FileResponse(path, media_type="text/csv", filename=path.name)


def _jsonable(v):
    """numpy 标量转原生类型，避免 JSON 序列化失败。"""
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        if math.isnan(float(v)):
            return None
        return float(v)
    return v


@app.post("/api/models/{model_id}/predict", response_model=PredictResponse)
async def api_predict(
    model_id: str,
    file: UploadFile | None = File(None),
    sample: str | None = Form(None),
    threshold: float = Form(0.5),
):
    if file is None and not sample:
        raise HTTPException(400, "需提供上传文件 (file) 或内置示例名 (sample)")
    try:
        bundle = get_bundle(model_id)
    except KeyError:
        raise HTTPException(404, f"模型不存在: {model_id}")
    except FileNotFoundError as e:
        raise HTTPException(500, str(e))

    if file is not None:
        try:
            df = pd.read_csv(file.file)
        except Exception as e:
            raise HTTPException(400, f"CSV 解析失败: {e}")
    else:
        path = SAMPLES_DIR / f"{sample}.csv"
        if not path.exists():
            raise HTTPException(404, f"示例不存在: {sample}")
        df = pd.read_csv(path)

    try:
        proba, pred = run_prediction(bundle, df, threshold=threshold)
    except ValueError as e:
        raise HTTPException(422, str(e))

    has_xy = {"WaferID", "X", "Y"}.issubset(df.columns)
    rows = []
    for i in range(len(df)):
        row = {"proba": float(proba[i]), "pred": int(pred[i])}
        if has_xy:
            row["WaferID"] = _jsonable(df.iloc[i].get("WaferID"))
            row["X"] = _jsonable(df.iloc[i].get("X"))
            row["Y"] = _jsonable(df.iloc[i].get("Y"))
        rows.append(row)

    wafer_ids: list[float | int] = []
    if "WaferID" in df.columns:
        wafer_ids = sorted({_jsonable(w) for w in df["WaferID"].unique()})

    return PredictResponse(
        model_id=model_id,
        target=bundle["target"],
        n=int(len(df)),
        threshold=float(threshold),
        summary={
            "pred_pass": int(pred.sum()),
            "pred_fail": int((pred == 0).sum()),
            "mean_proba": float(proba.mean()),
            "wafer_count": len(wafer_ids),
        },
        wafer_ids=wafer_ids,
        importance=feature_importance(bundle, top_n=25),
        rows=rows,
    )


# 生产环境托管前端构建产物（dev 时前端独立运行在 5173）
_frontend_dist = repo_root() / "app" / "frontend" / "dist"
if _frontend_dist.is_dir():
    app.mount("/", StaticFiles(directory=_frontend_dist, html=True), name="frontend")
