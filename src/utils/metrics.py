"""适用于分类与回归任务的评估指标。"""

from __future__ import annotations

from typing import Optional

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)


def evaluate_model(model, X_val, y_val, task: str = "auto") -> dict:
    """为给定模型计算一组相关的评估指标。

    Parameters
    ----------
    model : estimator
        已拟合的模型，需有 ``predict`` 方法（可选地还有 ``predict_proba``）。
    X_val, y_val : np.ndarray
        验证集特征与标签。
    task : str
        ``"classification"``、``"regression"`` 或 ``"auto"``（根据 y 自动推断）。

    Returns
    -------
    dict
        指标名称 → 指标值。
    """
    y_pred = model.predict(X_val)
    if task == "auto":
        task = _infer_task(y_val)

    if task == "classification":
        metrics = {"accuracy": accuracy_score(y_val, y_pred)}
        proba = getattr(model, "predict_proba", None)
        if proba is not None:
            try:
                metrics["roc_auc"] = roc_auc_score(y_val, proba(X_val)[:, 1])
            except ValueError:
                pass  # 单类别验证集（无法计算 ROC AUC）
    else:
        metrics = {
            "mse": mean_squared_error(y_val, y_pred),
            "rmse": float(np.sqrt(mean_squared_error(y_val, y_pred))),
            "mae": mean_absolute_error(y_val, y_pred),
            "r2": r2_score(y_val, y_pred),
        }
    return metrics


def _infer_task(y: np.ndarray) -> str:
    unique = np.unique(y)
    return "classification" if unique.size <= 2 else "regression"