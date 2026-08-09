"""模型加载、输入校验、推理、特征元信息抽取。"""

from __future__ import annotations

import pickle
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .features import build_feature_matrix, split_features

REQUIRED_META = ("WaferID", "X", "Y")


def load_bundle(path: Path) -> dict:
    """加载 {features, target, model} 模型包；.pkl 自动尝试 joblib 再退回 pickle。"""
    p = str(path)
    if not p.endswith(".pkl"):
        raise ValueError(f"仅支持 .pkl 模型文件，收到: {path}")
    try:
        return joblib.load(p)
    except Exception:
        with open(p, "rb") as f:
            return pickle.load(f)


def validate_input(df_input: pd.DataFrame, features: list[str]):
    """返回 (missing_meta, missing_base)。空列表表示通过。"""
    base, _, _ = split_features(features)
    missing_meta = [c for c in REQUIRED_META if c not in df_input.columns]
    missing_base = [c for c in base if c not in df_input.columns]
    return missing_meta, missing_base


def run_prediction(bundle: dict, df_input: pd.DataFrame, threshold: float = 0.5):
    """复现特征工程并推理，返回 (proba, pred)。"""
    features = bundle["features"]
    missing_meta, missing_base = validate_input(df_input, features)
    if missing_meta:
        raise ValueError(f"缺少必要坐标列: {missing_meta}")
    if missing_base:
        raise ValueError(
            f"缺少 {len(missing_base)} 个原始探针特征列，例如 {missing_base[:5]}"
        )
    X = build_feature_matrix(df_input, features)
    model = bundle["model"]
    proba = model.predict_proba(X)[:, 1]
    pred = (proba >= threshold).astype(int)
    return proba, pred


def _group_of(feature: str) -> str:
    if feature.endswith("_spatial"):
        return "spatial"
    if feature.endswith("_offset"):
        return "offset"
    return "base"


def feature_importance(bundle: dict, top_n: int = 25) -> list[dict]:
    """模型特征重要性 Top N（XGBoost=gain，LightGBM=split）。"""
    model = bundle["model"]
    feats = bundle["features"]
    imp = getattr(model, "feature_importances_", None)
    if imp is None:
        return []
    s = (pd.Series(np.asarray(imp, dtype=float), index=feats)
         .sort_values(ascending=False).head(top_n))
    return [
        {"feature": f, "importance": float(v), "group": _group_of(f)}
        for f, v in s.items()
    ]


def feature_groups(bundle: dict) -> list[dict]:
    """自动从特征名后缀分组的统计。"""
    base, sp, of = split_features(bundle["features"])
    groups = [{
        "key": "base", "name": "原始探针参数", "count": len(base),
        "desc": "PROBE_TEST_* 量产前探针测量值",
    }]
    if sp:
        groups.append({
            "key": "spatial", "name": "空间邻域均值", "count": len(sp),
            "desc": "每个 Wafer 内按 X/Y 网格取 4-邻域均值",
        })
    if of:
        groups.append({
            "key": "offset", "name": "离群偏移", "count": len(of),
            "desc": "Wafer 内 (v - median) / (1.4826 · MAD)",
        })
    return groups


def input_columns(bundle: dict) -> list[str]:
    """预测输入所需列：坐标元数据 + 原始探针列。"""
    base, _, _ = split_features(bundle["features"])
    return list(REQUIRED_META) + base
