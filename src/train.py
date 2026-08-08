"""XGBoost 与 LightGBM 模型的训练工具。

本模块对外暴露一个统一、单一的 ``train_model`` 接口，使 notebooks 与脚本
无需重写训练逻辑即可在 XGBoost 与 LightGBM 之间切换。
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np

from src.utils.data_loader import load_data
from src.utils.metrics import evaluate_model

logger = logging.getLogger(__name__)

SUPPORTED_LIBRARIES = ("xgboost", "lightgbm")


def _build_model(library: str, params: dict):
    """返回 ``library`` 对应的未初始化模型对象。"""
    if library == "xgboost":
        import xgboost as xgb

        return xgb.XGBRegressor(**params) if _is_regression(params) else xgb.XGBClassifier(**params)
    if library == "lightgbm":
        import lightgbm as lgb

        return lgb.LGBMRegressor(**params) if _is_regression(params) else lgb.LGBMClassifier(**params)
    raise ValueError(f"Unsupported library: {library!r}. Choose from {SUPPORTED_LIBRARIES}.")


def _is_regression(params: dict) -> bool:
    objective = params.get("objective", "")
    return "reg" in objective


def train_model(
    library: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: Optional[np.ndarray] = None,
    y_val: Optional[np.ndarray] = None,
    params: Optional[dict] = None,
    early_stopping_rounds: Optional[int] = 50,
    verbose: bool = True,
):
    """训练 XGBoost 或 LightGBM 模型。

    Parameters
    ----------
    library : str
        ``"xgboost"`` 或 ``"lightgbm"``。
    X_train, y_train : np.ndarray
        训练集特征与标签。
    X_val, y_val : np.ndarray, optional
        验证集特征与标签，用于早停（early stopping）。
    params : dict, optional
        模型超参数（原样传给对应库）。
    early_stopping_rounds : int, optional
        若验证集指标连续多轮未有改进，则在此轮数后停止训练。
    verbose : bool
        是否输出训练日志。

    Returns
    -------
    model
        训练完成的估计器。
    dict
        在验证集上计算的评估指标。
    """
    if library not in SUPPORTED_LIBRARIES:
        raise ValueError(f"library must be one of {SUPPORTED_LIBRARIES}, got {library!r}")

    params = params or {}
    model = _build_model(library, params)

    if X_val is not None and y_val is not None:
        eval_set = [(X_val, y_val)]
        model.fit(
            X_train,
            y_train,
            eval_set=eval_set,
            early_stopping_rounds=early_stopping_rounds,
            verbose=verbose,
        )
    else:
        model.fit(X_train, y_train)

    metrics: dict = {}
    if X_val is not None and y_val is not None:
        metrics = evaluate_model(model, X_val, y_val)

    if verbose:
        logger.info("Trained %s model on %d samples.", library, len(y_train))
        logger.info("Validation metrics: %s", metrics)

    return model, metrics


def train_model_from_csv(
    library: str,
    data_path: str,
    target_column: str,
    params: Optional[dict] = None,
    test_size: float = 0.2,
    random_state: int = 42,
    **kwargs,
):
    """直接从 CSV 文件训练模型（便捷封装）。

    Notebok 中若想复用 ``data_loader`` 的切分逻辑，用此函数即可。
    """
    X_train, X_test, y_train, y_test = data_loader_split(data_path, target_column, test_size, random_state)
    return train_model(library, X_train, y_train, X_test, y_test, params=params, **kwargs)


def data_loader_split(*args, **kwargs):
    """为 notebook 便捷性保留的简单别名。"""
    from src.utils.data_loader import split_data

    return split_data(*args, **kwargs)


if __name__ == "__main__":
    # 最小烟雾测试：加载 Titanic 类似数据的占位逻辑。
    print("Run notebooks to see examples. Placeholder train.py main block.")