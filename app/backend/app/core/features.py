"""特征工程 —— 与 notebooks/wafer_yield 内联实现严格一致。

预测时按模型记录的特征列复现空间邻域 / 离群偏移两步工程。算法改动会破坏
与训练口径的一致性，禁止随意修改。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

SPATIAL_SUFFIX = "_spatial"
OFFSET_SUFFIX = "_offset"


def split_features(features: list[str]) -> tuple[list[str], list[str], list[str]]:
    """把模型特征拆成 (base, spatial, offset) 三组。"""
    base, spatial, offset = [], [], []
    for f in features:
        if f.endswith(SPATIAL_SUFFIX):
            spatial.append(f)
        elif f.endswith(OFFSET_SUFFIX):
            offset.append(f)
        else:
            base.append(f)
    return base, spatial, offset


def grid_neighbor_mean(values, fill=np.nan):
    """二维网格 4-邻域（上下左右）均值；无有效邻居时回填 fill。"""
    a = np.asarray(values, dtype=float).copy()
    n_rows, n_cols = a.shape
    out = np.full_like(a, np.nan)
    for i in range(n_rows):
        for j in range(n_cols):
            if not np.isfinite(a[i, j]):
                continue
            nbrs = []
            for di, dj in ((0, -1), (0, 1), (-1, 0), (1, 0)):
                u, v = i + di, j + dj
                if 0 <= u < n_rows and 0 <= v < n_cols and np.isfinite(a[u, v]):
                    nbrs.append(a[u, v])
            out[i, j] = float(np.mean(nbrs)) if nbrs else fill
    return out


def add_spatial_features(df, feature_cols, lot_col="WaferID", x_col="X", y_col="Y",
                         suffix=SPATIAL_SUFFIX):
    """每个 Wafer 内按 X/Y 网格取真·4-邻域均值（边缘回填自身值）。"""
    df = df.copy()
    feature_cols = list(feature_cols)
    new_cols = {f"{c}{suffix}": np.full(len(df), np.nan) for c in feature_cols}
    for _group, sub in df.groupby(lot_col):
        rows, cols = sub[y_col].unique(), sub[x_col].unique()
        for col in feature_cols:
            cell = sub.pivot_table(index=y_col, columns=x_col, values=col, aggfunc="mean")
            cell = cell.reindex(index=rows, columns=cols)
            nb = grid_neighbor_mean(cell.to_numpy(dtype=float))
            for r_i, r_y in enumerate(rows):
                for c_i, c_x in enumerate(cols):
                    pos_mask = (sub[x_col] == c_x) & (sub[y_col] == r_y)
                    if pos_mask.sum() == 0:
                        continue
                    die_idx = pos_mask.index[pos_mask]
                    this = df.loc[die_idx[0], col]
                    nbv = nb[r_i, c_i]
                    new_cols[f"{col}{suffix}"][die_idx] = this if not np.isfinite(nbv) else nbv
    return pd.concat([df, pd.DataFrame(new_cols, index=df.index)], axis=1)


def add_lot_offset(df, feature_cols, lot_col="WaferID", suffix=OFFSET_SUFFIX):
    """离群偏移：(v - median) / (1.4826 * MAD)，分母保护 1e-6。"""
    df = df.copy()
    new_cols = {}
    for col in feature_cols:
        med = df.groupby(lot_col)[col].transform("median")
        mad = df.groupby(lot_col)[col].transform(lambda s: np.median(np.abs(s - s.median())))
        mad_safe = np.where(mad > 0, mad, 1e-6)
        new_cols[f"{col}{suffix}"] = 1.4826 * (df[col] - med) / mad_safe
    return pd.concat([df, pd.DataFrame(new_cols, index=df.index)], axis=1)


def build_feature_matrix(df_input: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """按 features 自动判断并复现所需特征工程，返回与 features 列顺序一致的矩阵。"""
    base, spatial_cols, offset_cols = split_features(features)
    df = df_input.copy()
    if spatial_cols:
        df = add_spatial_features(df, base)
    if offset_cols:
        df = add_lot_offset(df, base)
    return df[features]
