# -*- coding: utf-8 -*-
"""
侧信道攻击神经网络模型定义模块 (model.py)

提供两种轻量级 PyTorch 模型用于公平消融对比:
  1. `SCAMLP`   : 多层感知机基线（含 BatchNorm1d + ReLU + Dropout），对采样点位置逐点敏感；
  2. `SCACNN1D` : 一维卷积网络 + 局部平均池化 (`AvgPool1d`)，通过局部感受野与平滑池化抵抗时钟抖动/采样错位。
附带 `count_params(model)` 可训练参数统计函数。
"""

from __future__ import annotations

from typing import Sequence
import torch
import torch.nn as nn


def count_params(model: nn.Module) -> int:
    """统计模型中可训练参数的总数量。"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


class SCAMLP(nn.Module):
    """
    侧信道多层感知机基线模型 (MLP)。
    直接将长度为 `trace_len` 的一维轨迹展开输入全连接层，适合严格对齐轨迹，
    但在存在随机时钟错位 (--desync-max > 0) 时性能易退化。
    """

    def __init__(
        self,
        trace_len: int,
        num_classes: int = 9,
        hidden_dims: Sequence[int] = (256, 128),
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        if trace_len <= 0:
            raise ValueError(f"trace_len 必须为正整数，当前为 {trace_len}")

        self.trace_len = int(trace_len)
        self.num_classes = int(num_classes)

        layers: list[nn.Module] = []
        in_dim = self.trace_len
        for h_dim in hidden_dims:
            layers.extend(
                [
                    nn.Linear(in_dim, int(h_dim)),
                    nn.BatchNorm1d(int(h_dim)),
                    nn.ReLU(inplace=True),
                    nn.Dropout(p=float(dropout)),
                ]
            )
            in_dim = int(h_dim)

        layers.append(nn.Linear(in_dim, self.num_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 兼容 (B, L) 与 (B, 1, L) 两种输入张量形状
        if x.ndim == 3:
            x = x.view(x.size(0), -1)
        return self.net(x)


class SCACNN1D(nn.Module):
    """
    侧信道一维卷积神经网络 (1D-CNN)。

    参考 ASCAD 侧信道架构设计思想，采用三阶段 `Conv1d + BatchNorm1d + ReLU + AvgPool1d(2)`：
      - `AvgPool1d` 相比 `MaxPool1d` 能保留脉冲积分能量而不易被高频热噪声尖峰误导；
      - 多级局部池化在不破坏轨迹宏观时序区间定位的前提下，提供对局部时钟抖动/采样点平移的鲁棒性。
    """

    def __init__(
        self,
        trace_len: int,
        num_classes: int = 9,
        base_channels: int = 16,
        fc_dim: int = 128,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        if trace_len < 16:
            raise ValueError(f"SCACNN1D 要求 trace_len >= 16，当前为 {trace_len}")

        self.trace_len = int(trace_len)
        self.num_classes = int(num_classes)

        c1 = int(base_channels)
        c2 = c1 * 2
        c3 = c1 * 4

        self.features = nn.Sequential(
            # Stage 1: 较大卷积核捕捉瞬态电流脉冲包络，AvgPool1d 吸收小幅采样平移
            nn.Conv1d(1, c1, kernel_size=7, stride=1, padding=3, bias=False),
            nn.BatchNorm1d(c1),
            nn.ReLU(inplace=True),
            nn.AvgPool1d(kernel_size=2, stride=2),
            # Stage 2: 中尺度局部组合特征提取
            nn.Conv1d(c1, c2, kernel_size=5, stride=1, padding=2, bias=False),
            nn.BatchNorm1d(c2),
            nn.ReLU(inplace=True),
            nn.AvgPool1d(kernel_size=2, stride=2),
            # Stage 3: 高层时序抗错位表示
            nn.Conv1d(c2, c3, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm1d(c3),
            nn.ReLU(inplace=True),
            nn.AvgPool1d(kernel_size=2, stride=2),
        )

        # 动态推断卷积输出展平维度，无缝适配 trace_len=100、700 (ASCAD) 等任意长度
        with torch.no_grad():
            dummy = torch.zeros(1, 1, self.trace_len)
            flat_dim = int(self.features(dummy).numel())

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=float(dropout)),
            nn.Linear(flat_dim, int(fc_dim)),
            nn.BatchNorm1d(int(fc_dim)),
            nn.ReLU(inplace=True),
            nn.Dropout(p=float(dropout)),
            nn.Linear(int(fc_dim), self.num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 2:
            x = x.unsqueeze(1)  # (B, L) -> (B, 1, L)
        feat = self.features(x)
        return self.classifier(feat)


def build_model(
    model_type: str,
    trace_len: int,
    num_classes: int,
    dropout: float = 0.2,
) -> nn.Module:
    """按模型类型名称 ('cnn' 或 'mlp') 构建对应 PyTorch 模型实例。"""
    mtype = model_type.lower().strip()
    if mtype == "cnn":
        return SCACNN1D(trace_len=trace_len, num_classes=num_classes, dropout=dropout)
    if mtype == "mlp":
        return SCAMLP(trace_len=trace_len, num_classes=num_classes, dropout=dropout)
    raise ValueError(f"不支持的模型类型: {model_type!r}，可选值为 ['cnn', 'mlp']")
