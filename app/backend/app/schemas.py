"""FastAPI 响应模型（OpenAPI 文档用）。"""

from __future__ import annotations

from pydantic import BaseModel


class ModelSummary(BaseModel):
    id: str
    name: str
    framework: str
    task: str
    target: str
    description: str
    notes: str


class FeatureGroup(BaseModel):
    key: str
    name: str
    count: int
    desc: str


class ImportanceItem(BaseModel):
    feature: str
    importance: float
    group: str


class ModelDetail(BaseModel):
    id: str
    name: str
    framework: str
    task: str
    target: str
    target_description: str
    description: str
    notes: str
    feature_count: int
    feature_groups: list[FeatureGroup]
    input_columns: list[str]
    importance_preview: list[ImportanceItem]
    output_example: dict | None = None


class PredictRow(BaseModel):
    WaferID: float | int | None = None
    X: float | int | None = None
    Y: float | int | None = None
    proba: float
    pred: int


class PredictSummary(BaseModel):
    pred_pass: int
    pred_fail: int
    mean_proba: float
    wafer_count: int


class PredictResponse(BaseModel):
    model_id: str
    target: str
    n: int
    threshold: float
    summary: PredictSummary
    wafer_ids: list[float | int]
    importance: list[ImportanceItem]
    rows: list[PredictRow]
