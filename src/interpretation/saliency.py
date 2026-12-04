# -*- coding: utf-8 -*-
"""基于梯度的 Saliency Map 工具（实验 E5 的可解释性分析）。

重要性定义：importance(p) = |∂logit/∂x(p) × x(p)| 对 4 个碱基通道求和，
即 Simonyan 梯度显著性在 one-hot 输入上的标准形式（grad × input 取绝对值）。
"""

from __future__ import annotations

import numpy as np
import torch


@torch.no_grad()
def predict_logits(model, X: np.ndarray, batch_size: int = 512) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(X), batch_size):
        xb = torch.from_numpy(X[i : i + batch_size])
        out.append(model(xb).numpy())
    return np.concatenate(out)


def saliency_importance(model, X: np.ndarray, batch_size: int = 256) -> np.ndarray:
    """逐样本逐位置重要性，输入 (n, 4, L)，输出 (n, L)。"""
    model.eval()
    out = []
    for i in range(0, len(X), batch_size):
        xb = torch.from_numpy(X[i : i + batch_size])
        xb.requires_grad_(True)
        logits = model(xb)
        (grads,) = torch.autograd.grad(logits.sum(), xb)
        imp = (grads * xb).abs().sum(dim=1).detach().numpy()
        out.append(imp)
    return np.vstack(out)


def signed_contributions(model, X: np.ndarray, batch_size: int = 256) -> np.ndarray:
    """带符号的 grad×input 贡献 (n, 4, L)：正值为支持预测为正类的证据，
    负值为反对证据。用于聚合 Logo。"""
    model.eval()
    out = []
    for i in range(0, len(X), batch_size):
        xb = torch.from_numpy(X[i : i + batch_size])
        xb.requires_grad_(True)
        logits = model(xb)
        (grads,) = torch.autograd.grad(logits.sum(), xb)
        contrib = (grads * xb).detach().numpy()
        out.append(contrib)
    return np.vstack(out)
