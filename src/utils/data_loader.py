"""工具辅助：数据加载与切分逻辑。

占位路径是刻意保留的 —— 运行前请替换为你的真实 CSV 路径。
"""

from __future__ import annotations

import os
from typing import Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


def load_data(path: str) -> pd.DataFrame:
    """加载 CSV（或其他 pandas 可读文件）为 DataFrame。"""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Data file not found: {path!r}")
    return pd.read_csv(path)


def split_data(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """标准的训练/测试集切分，返回 numpy 数组。"""
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=None,
    )
    return X_train.values, X_test.values, y_train.values, y_test.values


def load_and_split(
    path: str,
    target_column: str,
    test_size: float = 0.2,
    random_state: int = 42,
):
    """加载 CSV 并将其切分 X/y 的训练/测试数组。"""
    df = load_data(path)
    y = df[target_column]
    X = df.drop(columns=[target_column])
    return split_data(X, y, test_size=test_size, random_state=random_state)


def preview_dataframe(df: pd.DataFrame, n: int = 5) -> pd.DataFrame:
    """小工具：快速预览 DataFrame 的前几行。"""
    return df.head(n)