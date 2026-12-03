# -*- coding: utf-8 -*-
"""轻量级 1D CNN 模型定义（实验 E5）。

结构：3 个 Conv1d 块（卷积 + ReLU + 最大池化）+ 全局最大池化 + 全连接。
参数量约 5 万，CPU 可训练。
"""

from __future__ import annotations

import torch
import torch.nn as nn


class PromoterCNN(nn.Module):
    def __init__(self, in_channels: int = 4, seq_len: int = 300, dropout: float = 0.3):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(in_channels, 32, kernel_size=8, padding=4),
            nn.ReLU(),
            nn.MaxPool1d(4),                                   # 300 -> 75
            nn.Conv1d(32, 64, kernel_size=8, padding=4),
            nn.ReLU(),
            nn.MaxPool1d(4),                                   # 75 -> 18
            nn.Conv1d(64, 64, kernel_size=4, padding=2),
            nn.ReLU(),
            nn.AdaptiveMaxPool1d(1),                           # -> 1
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x)).squeeze(-1)   # logits, (batch,)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
