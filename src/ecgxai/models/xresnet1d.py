"""xresnet1d50: 1D XResNet (He et al. 2019, "Bag of tricks for image classification", CVPR) with the PTB-XL benchmark
head (Strodthoff et al. 2021, IEEE JBHI). Re-implemented from the paper descriptions (SPEC §4); no GPL code.

Stem 3 x (Conv-BN-ReLU), channels in->32->32->64, first stride 2, MaxPool1d(3, 2, 1); 4 stages of bottleneck blocks
(expansion 4) with [3, 4, 6, 3] blocks and widths [64, 128, 256, 512], kernel 5 on the middle conv (which carries
the stride); ResNet-D shortcuts (AvgPool + 1x1 conv + BN); last BN of each block zero-initialised. Head: concat
pooling -> BN -> Dropout 0.25 -> Linear(., 128) -> ReLU -> BN -> Dropout 0.5 -> Linear(128, C).
"""

import copy
from collections import OrderedDict

import torch
from torch import Tensor, nn

from ecgxai.models.layers import ConcatPool, ConvBN, ResidualSum, add

LAYERS = (3, 4, 6, 3)
WIDTHS = (64, 128, 256, 512)
EXPANSION = 4


class Bottleneck(nn.Module):
    def __init__(self, c_in: int, width: int, stride: int, k: int) -> None:
        super().__init__()
        c_out = width * EXPANSION
        self.conv1 = ConvBN(c_in, width, 1)
        self.conv2 = ConvBN(width, width, k, stride=stride)
        self.conv3 = ConvBN(width, c_out, 1, relu=False, zero_bn=True)
        short: list[nn.Module] = []
        if stride != 1:
            short.append(nn.AvgPool1d(stride, stride, ceil_mode=True))
        if c_in != c_out:
            short.append(ConvBN(c_in, c_out, 1, relu=False))
        self.shortcut = nn.Sequential(*short) if short else nn.Identity()
        self.sum = ResidualSum()
        self.relu = nn.ReLU(inplace=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.relu(add(self.sum, self.conv3(self.conv2(self.conv1(x))), self.shortcut(x)))


class XResNet1d(nn.Module):
    def __init__(self, n_classes: int, in_leads: int = 12, kernel_size: int = 5, widen: float = 1.0) -> None:
        super().__init__()
        widths = [max(1, int(round(w * widen))) for w in WIDTHS]
        self.stem = nn.Sequential(
            ConvBN(in_leads, 32, kernel_size, stride=2),
            ConvBN(32, 32, kernel_size),
            ConvBN(32, 64, kernel_size),
            nn.MaxPool1d(3, 2, 1),
        )
        c = 64
        stages = []
        for i, (n, w) in enumerate(zip(LAYERS, widths, strict=True)):
            blocks = []
            for j in range(n):
                blocks.append(Bottleneck(c, w, stride=2 if (i > 0 and j == 0) else 1, k=kernel_size))
                c = w * EXPANSION
            stages.append(nn.Sequential(*blocks))
        self.stage1, self.stage2, self.stage3, self.stage4 = stages
        self.pool = ConcatPool()
        self.head = nn.Sequential(
            nn.BatchNorm1d(2 * c),
            nn.Dropout(0.25),
            nn.Linear(2 * c, 128),
            nn.ReLU(inplace=False),
            nn.BatchNorm1d(128),
            nn.Dropout(0.5),
            nn.Linear(128, n_classes),
        )

    @property
    def last_conv_block(self) -> nn.Module:
        """Grad-CAM layer: output of stage 4, (N, 2048 * widen, T')."""
        return self.stage4

    def features(self, x: Tensor) -> Tensor:
        return self.stage4(self.stage3(self.stage2(self.stage1(self.stem(x)))))

    def embed(self, x: Tensor) -> Tensor:
        """(N, L, T) -> (N, 2 * 512 * 4 * widen) concat-pooled features (input of the head)."""
        return self.pool(self.features(x))

    def forward(self, x: Tensor) -> Tensor:
        """(N, L, T) normalised input -> (N, C) logits."""
        return self.head(self.embed(x))

    def fold_head_bn(self) -> "XResNet1d":
        """Copy (eval mode) with each head BatchNorm folded into the next Linear (exact in eval mode).

        zennit's SequentialMergeBatchNorm only merges a BN that follows a conv/linear; the two head BNs follow pooling
        and a ReLU, so LRP must run on this copy for relevance to be conserved (D-014).
        """
        m = copy.deepcopy(self).eval()
        layers = list(m.head)
        for i, layer in enumerate(layers):
            if isinstance(layer, nn.BatchNorm1d):
                j = next(k for k in range(i + 1, len(layers)) if isinstance(layers[k], nn.Linear))
                lin = layers[j]
                scale = layer.weight / torch.sqrt(layer.running_var + layer.eps)
                shift = layer.bias - layer.running_mean * scale
                with torch.no_grad():
                    lin.bias.add_(lin.weight @ shift)
                    lin.weight.mul_(scale[None, :])
                layers[i] = nn.Identity()
        m.head = nn.Sequential(*layers)
        return m

    def blocks_for_randomisation(self) -> "OrderedDict[str, nn.Module]":
        return OrderedDict(
            head=self.head,
            stage4=self.stage4,
            stage3=self.stage3,
            stage2=self.stage2,
            stage1=self.stage1,
            stem=self.stem,
        )


def xresnet1d50(n_classes: int, in_leads: int = 12, kernel_size: int = 5, widen: float = 1.0) -> nn.Module:
    """xresnet1d50 for (N, in_leads, T) inputs."""
    return XResNet1d(n_classes, in_leads, kernel_size, widen)
