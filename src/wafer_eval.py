"""晶圆良率预测的严谨评估工具。

在 ``wafer_features.evaluate_cv``（只有 AUC 均值/std + Top20% 命中率）之上的
科研级扩展：

- ``run_cv_experiment``   逐折完整记录 + OOF 预测，支持 GroupKFold / 随机切分
- ``bootstrap_ci``        均值 / 差值置信区间
- ``delong_roc_test``     DeLong 检验：两个分类器在**同一标签**上的 AUC 显著性
- ``wilcoxon_paired``     逐折配对指标的符号权检验（小样本稳健替身）
- ``youden_threshold`` / ``cost_threshold``  阈值选择（Youden / 成本感知）
- ``permutation_auc``     随机置换基线，判断模型是否显著优于随机
- ``calibration_summary`` 校准（Brier + 可靠性曲线数据）
- ``top_k_precision``     Top-k％ 命中率（相对随机基线锚定）

约定：标签 1 为正类（pass 合格）；所有指标以 `1 是正类` 计。
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Callable, List, Optional, Sequence, Tuple

import warnings

import numpy as np
import pandas as pd
from scipy import stats

from sklearn.model_selection import GroupKFold, KFold
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, roc_curve
from sklearn.calibration import calibration_curve

RANDOM_STATE = 42


@contextmanager
def warnings_ignore():
    """抑制训练期噪音告警（如直方图/线程建议），仅在评估内部使用。"""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield


# --------------------------------------------------------------------------- #
# 逐折交叉验证
# --------------------------------------------------------------------------- #
def run_cv_validation(
    X: pd.DataFrame,
    y: pd.Series,
    groups: Optional[pd.Series] = None,
    model: Optional[object] = None,
    model_factory: Optional[Callable] = None,
    split_type: str = "group",
    n_splits: int = 5,
    random_state: int = RANDOM_STATE,
    verbose: bool = True,
) -> dict:
    """逐折严谨交叉验证，返回折级指标与 OOF 预测。

    Parameters
    ----------
    X, y : 特征与标签（0/1，1=正类）
    groups : GroupKFold 的分组键（如 WaferID）
    model : 直接传入的**未拟合**模型对象（内部逐折 clone）
    model_factory : 无参可调用，每次返回一个新模型（推荐，天然无状态泄漏）
    split_type : "group"→GroupKFold，否则随机 KFold(shuffle)
    n_splits, random_state : 折数与随机种子

    Returns
    -------
    dict: folds / oof / mean 汇总
      - ``folds`` : DataFrame（fold, train_n, val_n, val_pos_rate, auc, pr_auc, brier）
      - ``oof``   : DataFrame（y_true, proba, fold）—— 汇总后的 OOF 预测
      - ``summary``: 各指标均值±std 与 bootstrap 置信区间
    """
    with warnings_ignore():
        y = pd.Series(np.asarray(y, dtype=int), index=X.index)
        if model_factory is None and model is None:
            from sklearn.ensemble import RandomForestClassifier
            model_factory = lambda: RandomForestClassifier(n_estimators=50, random_state=random_state)
        if model is not None and model_factory is None:
            factory = model.__class__
            from copy import deepcopy
            model_factory = lambda: deepcopy(model)

        if split_type == "group":
            if groups is None:
                raise ValueError("split_type='group' 必须提供 groups")
            splits = GroupKFold(n_splits=min(n_splits, groups.nunique())).split(X, y, groups)
        else:
            splits = KFold(n_splits=n_splits, shuffle=True, random_state=random_state).split(X)

        rows, parts = [], []
        for fold, (tr_idx, va_idx) in enumerate(splits, start=1):
            X_tr, X_va = X.iloc[tr_idx], X.iloc[va_idx]
            y_tr, y_va = y.iloc[tr_idx], y.iloc[va_idx]
            if y_va.nunique() < 2:
                if verbose:
                    print(f"[fold {fold}] 验证集只含单类，跳过：y∈{sorted(y_va.unique())}")
                continue
            m = model_factory()
            m.fit(X_tr, y_tr)
            proba = m.predict_proba(X_va)[:, 1]
            rows.append({
                "fold": fold,
                "train_count": int(len(X_tr)),
                "val_count": int(len(X_va)),
                "val_pos_rate": float(y_va.mean()),
                "auc": roc_auc_score(y_va, proba),
                "pr_auc": average_precision_score(y_va, proba),
                "brier": brier_score_loss(y_va, proba),
            })
            parts.append(pd.DataFrame({
                "y_true": y_va.to_numpy(),
                "proba": proba,
                "fold": fold,
            }, index=y_va.index))

        folds = pd.DataFrame(rows)
        oof = pd.concat(parts) if parts else pd.DataFrame(columns=["y_true", "proba", "fold"])

    summary = summarize_metrics(folds)
    return {"folds": folds, "oof": oof, "summary": summary}


def summarize_metrics(folds: pd.DataFrame, ci: float = 0.95, n_boot: int = 2000) -> dict:
    """把逐折指标折叠成 mean/std/CI 摘要。"""
    out = {}
    for m in ("auc", "pr_auc", "brier"):
        vals = folds[m].dropna().to_numpy()
        if len(vals) == 0:
            out[m] = {"mean": np.nan, "std": np.nan, "ci": (np.nan, np.nan)}
            continue
        lo, hi = bootstrap_ci(vals, stat=np.mean, n_boot=n_boot, ci=ci)
        out[m] = {"mean": float(vals.mean()), "std": float(vals.std(ddof=1)), "ci": (lo, hi), "n": int(len(vals))}
    return out


def bootstrap_ci(values: np.ndarray, stat=np.mean, n_boot: int = 2000, ci: float = 0.95, random_state: int = RANDOM_STATE) -> Tuple[float, float]:
    """对统计量做 bootstrap 百分位置信区间。"""
    vals = np.asarray(values, dtype=float)
    rng = np.random.default_rng(random_state)
    boots = np.empty(n_boot)
    for b in range(n_boot):
        boots[b] = stat(vals[rng.integers(0, len(vals), size=len(vals))])
    q = (1 - ci) / 2
    return float(np.quantile(boots, q)), float(np.quantile(boots, 1 - q))


# ----------------------------------------------------------------------
# 显著性检验
# ----------------------------------------------------------------------
def delong_roc_auc_var(y_true: Sequence, y_pred: Sequence) -> Tuple[float, float]:
    """DeLong 方差估计（1988），返回 (AUC, Var(AUC))。

    对每个正样本计算「它在负样本中的占比」D10，对每个负样本计算
    「低于它的正样本占比」D01，则
        Var(AUC) = Var(D10)/n1 + Var(D01)/n0
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred, dtype=float)
    n1 = int((y_true == 1).sum())
    n0 = int((y_true == 0).sum())
    if n1 == 0 or n0 == 0:
        return np.nan, np.nan
    auc = roc_auc_score(y_true, y_pred)
    p1 = y_pred[y_true == 1]
    p0 = y_pred[y_true == 0]
    d10 = np.array([((p0 < x).mean() + 0.5 * (p0 == x).mean()) for x in p1])
    d01 = np.array([((p1 > x).mean() + 0.5 * (p1 == x).mean()) for x in p0])
    var = d10.var(ddof=1) / n1 + d01.var(ddof=1) / n0
    return float(auc), float(var)


def delong_roc_test(y_true: Sequence, pred_a: Sequence, pred_b: Sequence) -> float:
    """DeLong 双尾检验：pred_a 与 pred_b 在同一组标签上的 AUC 是否显著不同。

    Returns
    -------
    p : float
    """
    _, v_a = delong_roc_auc_var(y_true, pred_a)
    _, v_b = delong_roc_auc_var(y_true, pred_b)
    auc_a = roc_auc_score(y_true, pred_a)
    auc_b = roc_auc_score(y_true, pred_b)

    y = np.asarray(y_true)
    pa = np.asarray(pred_a, dtype=float)
    pb = np.asarray(pred_b, dtype=float)
    n1 = int((y == 1).sum())
    n0 = int((y == 0).sum())
    p1a, p0a = pa[y == 1], pa[y == 0]
    p1b, p0b = pb[y == 1], pb[y == 0]
    d10a = np.array([((p0a < x).mean() + 0.5 * (p0a == x).mean()) for x in p1a])
    d01a = np.array([((p1a > x).mean() + 0.5 * (p1a == x).mean()) for x in p0a])
    d10b = np.array([((p0b < x).mean() + 0.5 * (p0b == x).mean()) for x in p1b])
    d01b = np.array([((p1b > x).mean() + 0.5 * (p1b == x).mean()) for x in p0b])
    cov = np.cov(d10a, d10b, ddof=1)[0, 1] / n1 + np.cov(d01a, d01b, ddof=1)[0, 1] / n0
    se = np.sqrt(max(v_a + v_b - 2 * cov, 1e-12))
    z = (auc_a - auc_b) / se
    p = 2.0 * (1.0 - stats.norm.cdf(abs(z)))
    return float(p)


def paired_permutation_pvalue(a: Sequence, b: Sequence, n_perm: int = 100000, random_state: int = RANDOM_STATE) -> float:
    """成对数据的置换检验（均值差）：假设检验 H0: mean(a)==mean(b)。

    样本量小（如逐折），用穷举/重采样符号置换，比 Wilcoxon 对极少量化更稳健。
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    n = len(a)
    diff = (a - b).mean()
    rng = np.random.default_rng(random_state)
    perms = np.empty(n_perm)
    for i in range(n_perm):
        flip = rng.integers(0, 2, size=n) * 2 - 1
        perms[i] = np.abs((a - b) * flip).mean()
    return float((perms >= abs(diff)).mean())


def auc_permutation_null(y_true: Sequence, proba: Sequence, n_perm: int = 1000, random_state: int = RANDOM_STATE) -> Tuple[float, List[float]]:
    """随机置换标签得到 AUC 的零分布，返回 (观测AUC, 零分布列表)。

    用于回答「该模型的判别力是否显著优于随机」。
    """
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(proba, dtype=float)
    obs = roc_auc_score(y, p)
    rng = np.random.default_rng(random_state)
    null = []
    for _ in range(n_perm):
        yp = rng.permutation(y)
        if np.unique(yp).size < 2:
            continue
        null.append(roc_auc_score(yp, p))
    return float(obs), null


# -----------------------------------------------------------------------------
# 阈值选择
# -----------------------------------------------------------------------------
def threshold_grid(y_true: Sequence, proba: Sequence) -> pd.DataFrame:
    """对从 0 到 1 的所有可能阈值，输出灵敏度/特异度/Youden J/代价。"""
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(proba, dtype=float)
    tpr, fpr, thr = roc_curve(y, p)
    youden = tpr - fpr
    return pd.DataFrame({"threshold": thr, "tpr": tpr, "fpr": fpr,
                         "specificity": 1 - fpr, "youden": youden}).iloc[::-1].reset_index(drop=True)


def youden_threshold(y_true: Sequence, proba: Sequence) -> float:
    """Youden J 最大化阈值（等价于灵敏度+特异度最大化）。"""
    g = threshold_grid(y_true, proba)
    return float(g.loc[g["youden"].idxmax(), "threshold"])


def cost_threshold(y_true: Sequence, proba: Sequence, cost_fn: float = 1.0, cost_fp: float = 1.0) -> Tuple[float, float]:
    """成本感知阈值：minimize  `cost_fn*FN + cost_fp*FP` （单位化：每个样本期望成本）。

    cost_fn / cost_fp 为错放比例的相对权重（默认 1:1 → 退化为最小错误率）。
    """
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(proba, dtype=float)
    n1 = (y == 1).sum()
    n0 = (y == 0).sum()
    tpr, fp, thr = roc_curve(y, p)
    fn = 1 - tpr
    fp_rate = fp
    per_unit = cost_fn * fn * (n1 / len(y)) + cost_fp * fp_rate * (n0 / len(y))
    i = int(np.argmin(per_unit))
    return float(thr[i]), float(per_unit[i])


# ----------------------------------------------------------------------------
# 校准
# ----------------------------------------------------------------------------
def calibration_table(y_true: Sequence, proba: Sequence, n_bins: int = 10) -> pd.DataFrame:
    """可靠性曲线（等距分箱）；同 Brier score 一起用于校准诊断。"""
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(proba, dtype=float)
    bin_prob, bin_true = calibration_curve(y, p, n_bins=n_bins, strategy="uniform")
    return pd.DataFrame({"bin": np.arange(len(bin_prob)) + 1, "mean_predicted": bin_prob, "empirical_rate": bin_true})


def top_k_precision(y_true: Sequence, proba: Sequence, frac: float = 0.2) -> float:
    """Top-frac 命中率：取概率最高的前 frac% 样本的正例占比。"""
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(proba, dtype=float)
    k = max(1, int(np.ceil(frac * len(p))))
    top = np.argsort(p)[-k:]
    return float(y[top].mean())


def random_anchor(y_true: Sequence) -> float:
    """随机基线命中率（=正例占比），用于给 top-k 结果做锚定。"""
    y = np.asarray(y_true, dtype=int)
    return float(y.mean())