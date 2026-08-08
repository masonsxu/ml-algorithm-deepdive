"""晶圆 探针→老化 良率预测的可复用特征与评估工具。

模块职责（供 notebooks 与脚本使用，仓库内使用绝对导入）：
- ``load_data``           加载探针+老化合并宽表与规格限值表
- ``scan_target_candidates``  按规格限自动扫描可用的 pass/fail 目标列
- ``auto_select_target``     从候选中挑选信息量最大的目标
- ``add_spatial_features``   按 Wafer 内 X/Y 网格取真·邻域均值
- ``add_lot_offset``         按 Wafer 的 median/MAD 计算离群偏移量
- ``get_columns``            按前缀/后缀筛选列名
- ``evaluate_cv``            GroupKFold / Random 分组交叉验证评估
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, KFold
from sklearn.metrics import roc_auc_score

DATA_DIR = "datasets/wafer_probe"
PROBE = "wafer_probe"


def load_data(
    data_dir: str = DATA_DIR,
    probe_name: str = "probe_combine.csv",
    limits_name: str = "test_limits.csv",
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """加载合并宽表与规格限值表。

    Returns
    -------
    df : DataFrame
        每行一个 Die: WaferID / X / Y / PROBE_TEST_* / BI_TEST_*
    limits : DataFrame
        参数 → 上下限（列: test, lo, hi）
    """
    import os
    from pathlib import Path

    # 优先从仓库根目录解析（兼容从任意 cwd 启动）
    root = Path(__file__).resolve().parents[1]
    base = root / data_dir
    df = pd.read_csv(base / probe_name)
    limits = pd.read_csv(base / limits_name)
    limits.columns = ["test", "lo", "hi"]
    return df, limits


def columns_by_prefix(df: pd.DataFrame, prefix: str) -> List[str]:
    """返回 DataFrame 中列名以 ``prefix`` 开头的列。"""
    return [c for c in df.columns if c.startswith(prefix)]


def scan_target_candidates(
    df: pd.DataFrame,
    limits: Optional[pd.DataFrame] = None,
    prefixes: Sequence[str] = ("BI_TEST_",),
    pass_range: Tuple[float, float] = (0.20, 0.90),
    max_unique: int = 3,
) -> pd.DataFrame:
    """扫描可用的二分类目标列。

    对每个在 ``test_limits.csv`` 中有规格的参数，生成
    ``参数值 ∈ [lo, hi]`` 的 pass/fail 标签，得到 pass 率。

    Parameters
    ----------
    df : DataFrame
    limits : DataFrame, optional
        规格表（列: test / lo / hi）；缺省时只统计数值分布而不判 pass。
    prefixes : 只扫描这些前缀的列（默认老化阶段 BI）
    pass_range : pass 率允许范围（排除 0%/100% 等无信息目标）
    max_unique : 有规格列中能构成二值目标的参考值（仅供诊断）

    Returns
    -------
    candidates : DataFrame（test/pass_rate/within_range/n_unique）
    """
    if limits is not None:
        lim = limits.set_index("test")
    rows: List[dict] = []
    for col in df.columns:
        if not any(col.startswith(p) for p in prefixes):
            continue
        if limits is not None and col not in lim.index:
            continue
        if limits is not None:
            lo, hi = lim.loc[col, "lo"], lim.loc[col, "hi"]
            passed = ((df[col] >= lo) & (df[col] <= hi)).astype(int)
            rate = passed.mean()
        else:  # 无规格时用「非缺失且 >> 0」做占位判读，仅为保持接口
            rate = float(df[col].notna().mean())
        rows.append(
            {
                "test": col,
                "pass_rate": rate,
                "in_range": pass_range[0] <= rate <= pass_range[1],
            }
        )
    out = pd.DataFrame(rows)
    return out


def auto_select_target(
    candidates: pd.DataFrame,
    evaluate_df: Optional[pd.DataFrame] = None,
    limits: Optional[pd.DataFrame] = None,
    prefer_rate: float = 0.5,
) -> str:
    """从候选目标中挑选最优目标列。

    优先选 ``pass_rate`` 落在允许范围且最接近该范围中点、信息量最大的列；
    若调用方传入 ``evaluate_df``/``limits``（均为 DataFrame），则改用
    AUC 信息量：对每个目标拟合一个快速 XGB 原型，取验证 AUC 最高者。
    """
    usable = candidates[candidates["in_range"]]
    if usable.empty:
        raise ValueError("没有通过 pass_rate 过滤的候选目标，请调整 pass_range。")
    if evaluate_df is None or limits is None:
        diff = (usable["pass_rate"] - prefer_rate).abs()
        return usable.iloc[int(np.argmin(diff))]["test"]
    return _pick_by_cv_auc(evaluate_df, usable["test"].tolist(), limits)


def _pick_by_cv_auc(df: pd.DataFrame, targets: List[str], limits: pd.DataFrame) -> str:
    """对多个候选目标分别做轻量 GroupKFold XGB，返回 AUC 最高者。"""
    import xgboost as xgb
    from sklearn.model_selection import GroupKFold

    lim = limits.set_index("test")
    best, best_auc = None, -1.0
    meta = [c for c in ("WaferID", "X", "Y", "Target") if c in df.columns]
    probe = [c for c in df.columns if c.startswith("PROBE_TEST_")]
    X = df[probe] if probe else df.drop(columns=meta)
    groups = df["WaferID"]
    for t in targets:
        lo, hi = lim.loc[t, "lo"], lim.loc[t, "hi"]
        y = ((df[t] >= lo) & (df[t] <= hi)).astype(int)
        gkf = GroupKFold(n_splits=5)
        aucs = []
        for tr_idx, va_idx in gkf.split(X, y, groups):
            if y.iloc[va_idx].nunique() < 2:
                continue
            m = xgb.XGBClassifier(n_estimators=50, max_depth=3, eval_metric="logloss", tree_method="hist")
            m.fit(X.iloc[tr_idx], y.iloc[tr_idx])
            aucs.append(roc_auc_score(y.iloc[va_idx], m.predict_proba(X.iloc[va_idx])[:, 1]))
        if not aucs:
            continue
        mean_auc = float(np.mean(aucs))
        if mean_auc > best_auc:
            best_auc, best = mean_auc, t
    if best is None:
        raise RuntimeError("候选目标都无法完成交叉验证。")
    return best


def score_target_candidates_by_auc(
    df: pd.DataFrame,
    candidates: pd.DataFrame,
    limits: pd.DataFrame,
    n_splits: int = 5,
) -> pd.DataFrame:
    """用轻量 GroupKFold-CV XGB 依次为每个候选目标打分，量化「探针特征对该
    目标的判别力」（可学性），作为目标选择的证据表。

    Returns
    -------
    DataFrame: test / pass_rate / mean_auc / n_folds
    """
    import xgboost as xgb

    lim = limits.set_index("test")
    meta = [c for c in ("WaferID", "X", "Y", "Target") if c in df.columns]
    probe = [c for c in df.columns if c.startswith("PROBE_TEST_")]
    if probe:  # 只用探针参数打分：预测时刻仅探针特征可得
        X = df[probe]
    else:
        X = df.drop(columns=meta)
    groups = df["WaferID"]
    usable = candidates[candidates["in_range"]]
    gkf = GroupKFold(n_splits=n_splits)
    rows = []
    for t in usable["test"]:
        lo, hi = lim.loc[t, "lo"], lim.loc[t, "hi"]
        y = pd.Series(((df[t] >= lo) & (df[t] <= hi)).astype(int), index=df.index)
        aucs = []
        for tr_idx, va_idx in gkf.split(X, y, groups):
            if y.iloc[va_idx].nunique() < 2:
                continue
            m = xgb.XGBClassifier(n_estimators=50, max_depth=3, eval_metric="logloss",
                                  tree_method="hist", verbosity=0, random_state=42)
            m.fit(X.iloc[tr_idx], y.iloc[tr_idx])
            aucs.append(roc_auc_score(y.iloc[va_idx], m.predict_proba(X.iloc[va_idx])[:, 1]))
        rate = float(candidates.loc[candidates["test"] == t, "pass_rate"].iloc[0])
        rows.append({"test": t, "pass_rate": rate,
                     "mean_auc": float(np.mean(aucs)) if aucs else np.nan,
                     "n_folds": len(aucs)})
    return pd.DataFrame(rows)


def select_target_by_cv_auc(
    df: pd.DataFrame,
    candidates: pd.DataFrame,
    limits: pd.DataFrame,
) -> str:
    """依据有证据的目标选择：对每个候选 pass/fail 目标做轻量 GroupKFold-CV XGB，
    取验证 AUC（可学性）最高的一列作为预测目标。

    Parameters
    ----------
    df : 原始数据
    candidates : ``scan_target_candidates`` 的输出
    limits: 规格表（列: test/lo/hi）
    """
    scored = score_target_candidates_by_auc(df, candidates, limits)
    scored = scored.dropna(subset=["mean_auc"])
    if scored.empty:
        raise RuntimeError("候选目标都无法完成交叉验证。")
    return scored.loc[scored["mean_auc"].idxmax(), "test"]


def grid_neighbor_mean(
    values: np.ndarray, fill: float = np.nan, iterations: int = 1
) -> np.ndarray:
    """对一个二维网格，计算每个点在 4-邻域（上下左右）内的均值。

    网格外/缺失格用 ``fill`` 处理；边缘格没有邻居时返回 NaN（由调用方
    决定回填自身值）。

    Parameters
    ----------
    values : 2D ndarray
        其中已存在的 Die 用数值、缺失位置用 NaN 表示。
    """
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


def add_spatial_features(
    df: pd.DataFrame,
    feature_cols: Sequence[str],
    lot_col: str = "WaferID",
    x_col: str = "X",
    y_col: str = "Y",
    suffix: str = "_spatial",
) -> pd.DataFrame:
    """为每个 Wafer 内的每个 Die 生成「上/下/左/右」邻域参数均值。

    实现思路（修正 easy 的 ``shift`` 近似法带来的 bug）：
    1) 按 lot（Wafer）分组；
    2) 组内把 X/Y 展开成完整二维网格（透视表），缺失格记 NaN；
    3) 对每个特征列调用 ``grid_neighbors`` 得到每个格的 4-邻域均值；
    4) 把网格值逐格回填到对应的 Die 行。

    边缘/孤立格的均值是 NaN，回填时用该 Die 自身值替代（视为该方向
    无邻居）。
    """
    df = df.copy()
    feature_cols = list(feature_cols)
    new_cols: dict = {f"{c}{suffix}": np.full(len(df), np.nan) for c in feature_cols}
    for group, sub in df.groupby(lot_col):
        index = sub.index
        rows, cols = (
            sub[y_col].unique(),
            sub[x_col].unique(),
        )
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
    df = pd.concat([df, pd.DataFrame(new_cols, index=df.index)], axis=1)
    return df


def add_lot_offset(
    df: pd.DataFrame,
    feature_cols: Sequence[str],
    lot_col: str = "WaferID",
    suffix: str = "_offset",
) -> pd.DataFrame:
    """离群偏移特征：某 Die 参数相对所在 Wafer 中位数的 MAD 归一化偏移。

    偏移量 = (v - median) / (1.4826 * MAD)，其中 MAD 为该 Wafer
    该参数的绝对中位差；分母保护为 1e-6 避免除零。
    """
    df = df.copy()
    new_cols: dict = {}
    for col in feature_cols:
        med = df.groupby(lot_col)[col].transform("median")
        mad = df.groupby(lot_col)[col].transform(lambda s: np.median(np.abs(s - s.median())))
        mad_safe = np.where(mad > 0, mad, 1e-6)
        new_cols[f"{col}{suffix}"] = 1.4826 * (df[col] - med) / mad_safe
    df = pd.concat([df, pd.DataFrame(new_cols, index=df.index)], axis=1)
    return df


def min_var_filter(df: pd.DataFrame, feature_cols: Sequence[str], min_var: float = 1e-8) -> List[str]:
    """剔除方差接近 0（近常量）的特征，返回过滤后的列。"""
    kept = []
    for c in feature_cols:
        if float(df[c].var()) > min_var:
            kept.append(c)
    return kept


def evaluate_cv(
    X: pd.DataFrame,
    y: pd.Series,
    groups: Optional[pd.Series] = None,
    split_type: str = "group",
    model=None,
    n_splits: int = 5,
    random_state: int = 42,
) -> dict:
    """按 Group（Wafer）或随机切分做交叉验证，输出 AUC、Top20% 命中率。

    Parameters
    ----------
    X, y : 特征与标签
    groups : 分组键（GroupKFold 用）
    split_type : "group" 用 GroupKFold；"random" 用 KFold(shuffle)
    model : sklearn 数据集
    n_splits, random_state : 折叠数与随机种子

    Returns
    -------
    dict
        键：mean_auc / std_auc / top20_precision（命中率）
    """
    if model is None:
        from sklearn.ensemble import RandomForestClassifier

        model = RandomForestClassifier(n_estimators=50, random_state=random_state)

    y = y.astype(int)
    if split_type == "group":
        splitter = GroupKFold(n_splits=min(n_splits, len(groups.unique())))
        splits = splitter.split(X, y, groups)
    else:
        splitter = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        splits = splitter.split(X)

    aucs, top20 = [], []
    for tr_idx, va_idx in splits:
        X_tr, X_va = X.iloc[tr_idx], X.iloc[va_idx]
        y_tr, y_va = y.iloc[tr_idx], y.iloc[va_idx]
        if y_va.nunique() < 2:
            continue
        m = model
        m.fit(X_tr, y_tr)
        proba = m.predict_proba(X_va)[:, 1]
        aucs.append(roc_auc_score(y_va, proba))
        k20 = int(np.ceil(0.2 * len(y_va)))
        top_idx = np.argsort(proba)[-k20:]
        top20.append(float(y_va.iloc[top_idx].mean()))
    if not aucs:
        return {"mean_auc": np.nan, "std_auc": np.nan, "top20_precision": np.nan}
    return {
        "mean_auc": float(np.mean(aucs)),
        "std_auc": float(np.std(aucs)),
        "top20_precision": float(np.mean(top20)),
    }


def build_binary_target(
    df: pd.DataFrame, target_col: str, limits: pd.DataFrame
) -> pd.Series:
    """由规格限值把某参数列转成 0/1 标签（1=pass 合格）。"""
    r = limits.set_index("test").loc[target_col]
    return ((df[target_col] >= r["lo"]) & (df[target_col] <= r["hi"])).astype(int)