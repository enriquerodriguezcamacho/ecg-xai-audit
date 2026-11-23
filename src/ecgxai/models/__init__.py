"""Model zoo (SPEC §4)."""

from torch import nn

from ecgxai.models.resnet1d_wang import resnet1d_wang
from ecgxai.models.xresnet1d import xresnet1d50

ARCHS = {"resnet1d_wang": resnet1d_wang, "xresnet1d50": xresnet1d50}


def build_model(arch: str, n_classes: int, in_leads: int = 12, **kw) -> nn.Module:
    """Instantiate an architecture by name (``ARCHS``); extra keywords go to the constructor (xresnet1d50 only)."""
    if arch not in ARCHS:
        raise ValueError(f"unknown arch {arch!r}; choose from {sorted(ARCHS)}")
    return ARCHS[arch](n_classes=n_classes, in_leads=in_leads, **kw)
