"""XGBoost 与 LightGBM 模型的预测工具。

专注于加载序列化模型、生成预测，以及以统一格式输出预测结果
（例如 DataFrame 或 CSV）。
"""

from __future__ import annotations

from typing import Optional, Union

import numpy as np
import pandas as pd


def load_model(library: str, path: str):
    """加载序列化模型。

    Parameters
    ----------
    library : str
        ``"xgboost"`` 或 ``"lightgbm"``。
    path : str
        序列化模型文件的路径。

    Returns
    -------
    model
        加载后的估计器。
    """
    if library == "xgboost":
        import xgboost as xgb

        return xgb.XGBRegressor()
    if library == "lightgbm":
        import lightgbm as lgb

        return lgb.Booster(model_file=path) if path.endswith((".model", ".txt")) else lgb.LGBMRegressor()
    raise ValueError(f"Unsupported library: {library!r}")


def predict(
    model,
    X: Union[np.ndarray, pd.DataFrame],
    library: Optional[str] = None,
) -> np.ndarray:
    """返回特征 ``X`` 的原生预测结果。"""
    return model.predict(X)


def predict_and_save(
    model,
    X: Union[np.ndarray, pd.DataFrame],
    output_path: str,
    library: Optional[str] = None,
):
    """预测结果并以 CSV 形式写出，含一行 ``prediction`` 列。"""
    preds = predict(model, X, library)
    pd.DataFrame({"prediction": preds}).to_csv(output_path, index=False)
    return preds