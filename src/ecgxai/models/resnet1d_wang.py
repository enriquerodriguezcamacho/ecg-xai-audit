"""ResNet baseline of Wang et al. 2017 ("Time series classification from scratch with deep neural networks: a strong
baseline", IJCNN), as used in the PTB-XL benchmark (Strodthoff et al. 2021, IEEE JBHI). Re-implemented from the
paper description (SPEC §4); no code from GPL repositories.

Three residual blocks with 64-128-128 filters; each block is Conv(k=8)-BN-ReLU, Conv(k=5)-BN-ReLU, Conv(k=3)-BN, a
shortcut (1x1 conv + BN when the channel count changes, identity otherwise), the residual sum and a ReLU; then global
average pooling and a linear layer.
"""

from collections import OrderedDict

from torch import Tensor, nn

from ecgxai.models.layers import ConvBN, ResidualSum, add

FILTERS = (64, 128, 128)
KERNELS = (8, 5, 3)


class WangBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int) -> None:
        super().__init__()
        self.conv1 = ConvBN(c_in, c_out, KERNELS[0])
        self.conv2 = ConvBN(c_out, c_out, KERNELS[1])
        self.conv3 = ConvBN(c_out, c_out, KERNELS[2], relu=False)
        self.shortcut = ConvBN(c_in, c_out, 1, relu=False) if c_in != c_out else nn.Identity()
        self.sum = ResidualSum()
        self.relu = nn.ReLU(inplace=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.relu(add(self.sum, self.conv3(self.conv2(self.conv1(x))), self.shortcut(x)))


class ResNet1dWang(nn.Module):
    def __init__(self, n_classes: int, in_leads: int = 12) -> None:
        super().__init__()
        chans = (in_leads, *FILTERS)
        self.block1 = WangBlock(chans[0], chans[1])
        self.block2 = WangBlock(chans[1], chans[2])
        self.block3 = WangBlock(chans[2], chans[3])
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(FILTERS[-1], n_classes)

    @property
    def last_conv_block(self) -> nn.Module:
        """Grad-CAM layer: output of the last residual block, (N, 128, T)."""
        return self.block3

    def embed(self, x: Tensor) -> Tensor:
        """(N, L, T) -> (N, 128) penultimate features."""
        return self.pool(self.block3(self.block2(self.block1(x)))).flatten(1)

    def forward(self, x: Tensor) -> Tensor:
        """(N, L, T) normalised input -> (N, C) logits."""
        return self.fc(self.embed(x))

    def blocks_for_randomisation(self) -> "OrderedDict[str, nn.Module]":
        """Six groups for cascading randomisation, top to bottom (D-014): head = fc, stage4 = block3, stage3 = block2,
        stage2 = block1.conv3 + shortcut, stage1 = block1.conv2, stem = block1.conv1."""
        return OrderedDict(
            head=self.fc,
            stage4=self.block3,
            stage3=self.block2,
            stage2=nn.ModuleList([self.block1.conv3, self.block1.shortcut]),
            stage1=self.block1.conv2,
            stem=self.block1.conv1,
        )


def resnet1d_wang(n_classes: int, in_leads: int = 12) -> nn.Module:
    """Wang et al. 2017 ResNet for (N, in_leads, T) inputs; any T >= 1."""
    return ResNet1dWang(n_classes, in_leads)
