# -*- coding: utf-8 -*-
"""One-hot 序列编码模块。

编码规则（config.yaml features.onehot_unknown = 0.25）：
- A/C/G/T 分别映射为 4 维 one-hot 向量；
- N 等模糊碱基统一填充 0.25（四个通道各 0.25），保证输入维度固定为 (4, L)；
- 输出形状 (n, 4, L)，与 1D CNN 的 Conv1d 输入约定一致。
"""

from __future__ import annotations

import numpy as np

UNKNOWN_VALUE = 0.25

BASE_IDX = {"A": 0, "C": 1, "G": 2, "T": 3}


def one_hot_encode(seq: str, length: int | None = None, unknown: float = UNKNOWN_VALUE) -> np.ndarray:
    """单条序列 -> (4, L) 矩阵。length 不给时取序列自身长度。"""
    seq = seq.strip().upper()
    if length is None:
        length = len(seq)
    mat = np.full((4, length), unknown, dtype=np.float32)
    arr = np.frombuffer(seq.encode("ascii", errors="ignore"), dtype=np.uint8)[:length]
    for ch, idx in BASE_IDX.items():
        mat[idx, arr == ord(ch)] = 1.0
    return mat


def build_onehot_batch(sequences: list[str], length: int = 300,
                       unknown: float = UNKNOWN_VALUE) -> np.ndarray:
    """批量编码，形状 (n, 4, L)。要求所有序列等长。"""
    out = np.empty((len(sequences), 4, length), dtype=np.float32)
    for i, s in enumerate(sequences):
        out[i] = one_hot_encode(s, length, unknown)
    return out
