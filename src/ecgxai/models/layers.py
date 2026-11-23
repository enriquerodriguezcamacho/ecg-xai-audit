"""Building blocks shared by the architectures (SPEC §4): one ReLU instance per use, ``inplace=False``, and residual
additions through ``ResidualSum`` so that zennit applies its ``Norm`` rule to them (Anders et al. 2021, zennit).
"""

import torch
from torch import Tensor, nn
from zennit.layer import Sum


class ResidualSum(Sum):
    """Residual addition as a module: ``forward(torch.stack([a, b], dim=-1)) = a + b``."""

    def __init__(self) -> None:
        super().__init__(dim=-1)


def add(module: ResidualSum, a: Tensor, b: Tensor) -> Tensor:
    """a + b through ``module`` (the stacking keeps a single tensor input for zennit hooks)."""
    return module(torch.stack([a, b], dim=-1))


class ConvBN(nn.Sequential):
    """Conv1d (no bias, 'same'-style padding) immediately followed by BatchNorm1d, optionally a ReLU."""

    def __init__(self, c_in: int, c_out: int, k: int, stride: int = 1, relu: bool = True, zero_bn: bool = False):
        layers: list[nn.Module] = [
            nn.Conv1d(c_in, c_out, k, stride=stride, padding=k // 2 if k % 2 else 0, bias=False),
            nn.BatchNorm1d(c_out),
        ]
        if k % 2 == 0:  # even kernels: pad asymmetrically to keep the length ('same' for stride 1)
            layers.insert(0, nn.ConstantPad1d(((k - 1) // 2, k // 2), 0.0))
        if zero_bn:
            nn.init.zeros_(layers[-1].weight)
        if relu:
            layers.append(nn.ReLU(inplace=False))
        super().__init__(*layers)


class ConcatPool(nn.Module):
    """Concatenation of adaptive average and max pooling over time: (N, C, T) -> (N, 2C)."""

    def __init__(self) -> None:
        super().__init__()
        self.avg = nn.AdaptiveAvgPool1d(1)
        self.max = nn.AdaptiveMaxPool1d(1)

    def forward(self, x: Tensor) -> Tensor:
        return torch.cat([self.avg(x), self.max(x)], dim=1).flatten(1)
