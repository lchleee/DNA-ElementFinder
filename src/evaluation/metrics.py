# -*- coding: utf-8 -*-
"""评估指标模块。

统一计算六项分类指标（Accuracy、Precision、Recall、F1、ROC-AUC、MCC），
并输出混淆矩阵与 ROC 曲线图。所有训练/评估入口共用本模块，保证口径一致。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import sklearn
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def compute_metrics(y_true, y_pred, scores) -> dict:
    """scores 为连续分数（decision_function 或 predict_proba 的正类概率），
    仅用于 ROC-AUC；y_pred 已按各模型自身的阈值规则二值化。"""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    scores = np.asarray(scores)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, scores)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
        "n_samples": int(y_true.size),
        "n_positive": int(y_true.sum()),
    }


def save_metrics(record: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")


def plot_roc(y_true, scores, title: str, out_path: Path) -> None:
    """绘制 ROC 曲线并标注 AUC。"""
    fpr, tpr, _ = roc_curve(y_true, scores)
    auc = roc_auc_score(y_true, scores)
    fig, ax = plt.subplots(figsize=(5, 4.5), dpi=150)
    ax.plot(fpr, tpr, lw=1.8, label=f"ROC (AUC = {auc:.4f})")
    ax.plot([0, 1], [0, 1], ls="--", lw=1.0, color="grey", label="Chance")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(title, fontsize=11)
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def environment_info() -> dict:
    """记录评估环境，供论文实验环境表使用。"""
    import platform
    import sys

    return {
        "python": sys.version.split()[0],
        "sklearn": sklearn.__version__,
        "numpy": np.__version__,
        "platform": platform.platform(),
    }
