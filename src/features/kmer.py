# -*- coding: utf-8 -*-
"""K-mer 特征提取模块。

将 DNA 序列转换为 k-mer 频率向量：
- 词表为 4^k 个仅含 ACGT 的 k-mer，按字典序排列；
- 含 N 等模糊碱基的 k-mer 不计入任何桶；
- 频率 = 计数 / 有效 k-mer 总数（无有效 k-mer 时向量保持全 0）。
"""

from __future__ import annotations

from itertools import product

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

BASE_IDX = {"A": 0, "C": 1, "G": 2, "T": 3}

_KMER_VOCAB_CACHE: dict[int, list[str]] = {}


def kmer_vocab(k: int) -> list[str]:
    """返回按字典序排列的 4^k 个 k-mer（仅 ACGT）。"""
    if k not in _KMER_VOCAB_CACHE:
        _KMER_VOCAB_CACHE[k] = ["".join(p) for p in product("ACGT", repeat=k)]
    return _KMER_VOCAB_CACHE[k]


def _encode(seq: str) -> np.ndarray:
    """碱基 -> 0..3，其余（含 N）-> -1。"""
    arr = np.frombuffer(seq.upper().encode("ascii"), dtype=np.uint8)
    codes = np.full(arr.shape, -1, dtype=np.int64)
    for ch, idx in BASE_IDX.items():
        codes[arr == ord(ch)] = idx
    return codes


def kmer_frequencies(seq: str, k: int) -> np.ndarray:
    """单条序列的 k-mer 频率向量，长度 4^k。"""
    seq = seq.strip()
    if len(seq) < k:
        return np.zeros(4 ** k, dtype=np.float64)
    codes = _encode(seq)
    windows = sliding_window_view(codes, k)
    valid = (windows >= 0).all(axis=1)
    weights = 4 ** np.arange(k - 1, -1, -1)
    idx = windows[valid] @ weights
    counts = np.bincount(idx, minlength=4 ** k).astype(np.float64)
    total = counts.sum()
    if total > 0:
        counts /= total
    return counts


def build_kmer_matrix(sequences: list[str], k: int) -> np.ndarray:
    """批量 k-mer 频率矩阵，形状 (n, 4^k)。"""
    return np.vstack([kmer_frequencies(s, k) for s in sequences])
