# -*- coding: utf-8 -*-
"""随机森林特征重要性提取。

``RandomForestClassifier.feature_importances_`` 是长度 4^k 的不纯度下降均值，
维度顺序与 :func:`src.features.kmer.kmer_vocab` 的字典序一致。本模块把这条
向量映射回 k-mer 字符串，并按重要性降序截取 top-N，供论文 §5.6 的
"RF 特征重要性" 证据链与 ``results/metrics/rf_feature_importance.json`` 使用。
"""

from __future__ import annotations

import numpy as np

from src.features.kmer import kmer_vocab


def top_kmers(importances, k: int, top: int = 20, ndigits: int = 6) -> list[dict]:
    """返回按重要性降序排列的 top-N 个 k-mer。

    参数
    ----
    importances : array-like
        长度为 4^k 的特征重要性向量（顺序同 ``kmer_vocab(k)``）。
    k : int
        k-mer 长度，仅支持 3 或 4（与训练脚本一致）。
    top : int
        截取条数；小于等于 0 时返回空列表，大于 4^k 时返回全部。
    ndigits : int
        重要性保留的小数位，默认 6，与仓库中已发布的 JSON 一致。

    并列时按 ``kmer_vocab`` 的字典序稳定排序，保证同一模型重复运行结果一致。
    """
    imp = np.asarray(importances, dtype=float)
    expected = 4 ** k
    if imp.ndim != 1 or imp.shape[0] != expected:
        raise ValueError(
            f"特征重要性维度应为 ({expected},)，实际为 {imp.shape}；"
            f"k={k} 对应的 k-mer 词表长度为 {expected}")
    vocab = kmer_vocab(k)
    order = np.argsort(-imp, kind="stable")[:max(0, top)]
    return [
        {"kmer": vocab[int(i)], "importance": round(float(imp[int(i)]), ndigits)}
        for i in order
    ]
