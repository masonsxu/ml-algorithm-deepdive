"""wafer_yield 报告的统一样式与绘图助手。

统一 seaborn 主题 + 中文字体，并提供晶圆图 / ROC / PR / 校准曲线等
「汇报级」图表函数，供 01_feature_analysis / 02_xgboost / 03_lightgbm
三份 notebook 复用。
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns

_FONTS = ["PingFang SC", "Heiti TC", "Hiragino Sans GB", "Arial Unicode MS", "sans-serif"]


def apply_plot_style():
    """统一绘图样式：seaborn 白网格 + 中文字体 + 负号支持。"""
    sns.set_theme(style="whitegrid", context="notebook", font_scale=1.05)
    matplotlib.rcParams["font.sans-serif"] = _FONTS
    matplotlib.rcParams["axes.unicode_minus"] = False
    matplotlib.rcParams["figure.dpi"] = 100


def wafer_map(ax, x, y, c, vmin=None, vmax=None, cmap="RdBu_r",
              title: str = "", cbar_label: str = "", marker="o", s: int = 200, **scatter_kw):
    """在给定坐标轴上绘制晶圆 die 分布图（散点，颜色映射数值）。

    Parameters
    ----------
    x, y : 晶圆内坐标
    c : 颜色值（标签 / 概率 / 残差）
    """
    sc = ax.scatter(x, y, c=c, vmin=vmin, vmax=vmax, cmap=cmap,
                    s=s, edgecolor="k", linewidth=0.6, **scatter_kw)
    ax.set_xlabel("X"); ax.set_ylabel("Y")
    ax.set_title(title)
    ax.set_aspect("equal", adjustable="box")
    cb = ax.figure.colorbar(sc, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label(cbar_label)
    return sc


def roc_curve_plot(ax, y_true, proba, label: str = "", color=None):
    """单模型 ROC 曲线 + 对角随机基线。"""
    from sklearn.metrics import roc_curve, roc_auc_score
    fpr, tpr, _ = roc_curve(y_true, proba)
    auc = roc_auc_score(y_true, proba)
    ax.plot(fpr, tpr, lw=2, color=color, label=f"{label}" + (f" (AUC={auc:.3f})" if label else f"AUC={auc:.3f}"))
    ax.plot([0, 1], [0, 1], ls="--", color="gray", lw=1)
    ax.set_xlabel("FPR (1−特异度)")
    ax.set_ylabel("TPR（灵敏度）")
    ax.legend(loc="lower right")
    return auc


def pr_curve_plot(ax, y_true, proba, label: str = "", color=None):
    """单模型 PR 曲线（正例占比极低时比 ROC 更能反映真实质量）。"""
    from sklearn.metrics import precision_recall_curve, average_precision_score
    precision, recall, _ = precision_recall_curve(y_true, proba)
    ap = average_precision_score(y_true, proba)
    base = float(np.asarray(y_true).mean())
    ax.plot(recall, precision, lw=2, color=color, label=f"{label or 'model'} (AP={ap:.3f})")
    ax.axhline(base, ls="--", color="gray", lw=1, label=f"随机基线={base:.2f}")
    ax.set_xlabel("召回率 Recall"); ax.set_ylabel("精确率 Precision")
    ax.legend(loc="upper right")
    return ap


def calibration_plot(ax, y_true, proba, n_bins: int = 10, label: str = "", color=None):
    """可靠性曲线：预测概率 vs 实际比例。靠近对角线=校准良好。"""
    from sklearn.calibration import calibration_curve
    from sklearn.metrics import brier_score_loss
    bin_prob, bin_true = calibration_curve(y_true, proba, n_bins=n_bins, strategy="uniform")
    brier = brier_score_loss(y_true, proba)
    ax.plot(bin_prob, bin_true, marker="o", lw=2, color=color, label=f"{label} (Brier={brier:.4f})")
    ax.plot([0, 1], [0, 1], ls="--", color="gray", lw=1, label="完美校准")
    ax.set_xlabel("预测优品概率（分箱均值）"); ax.set_ylabel("实际优品比例")
    ax.legend(loc="lower right")
    return brier


def wafer_map_axes(n_wafer, ncols: int = 3):
    """生成晶圆图 subplot 网格。"""
    import math
    ncols = min(n_wafer, ncols)
    nrows = int(math.ceil(n_wafer / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.8 * ncols + 1, 4.2 * nrows), constrained_layout=True)
    return fig, np.atleast_1d(axes).ravel()


def save_fig(fig, path: Optional[str] = None):
    """可选保存图件到磁盘；path 为空时仅显示。"""
    if path is not None:
        fig.savefig(path, dpi=150, bbox_inches="tight")