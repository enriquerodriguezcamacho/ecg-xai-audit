"""Gradient-based course methods (SPEC §8.2): Saliency (Simonyan et al. 2014) and Input x Gradient (Shrikumar et al.
2016) via captum (Kokhlikyan et al. 2020)."""

from captum.attr import InputXGradient, Saliency
from torch import Tensor, nn

from ecgxai.leads import aggregate_groups
from ecgxai.xai.base import Explanation, XAIContext


def saliency(model: nn.Module, x: Tensor, targets: Tensor, ctx: XAIContext | None = None) -> Explanation:
    """Signed gradient of the target logit (abs=False, so the chain rule to the independent leads is valid)."""
    model.eval()
    g = Saliency(model).attribute(x.clone().requires_grad_(True), target=targets, abs=False).detach()
    return Explanation("saliency", "sensitivity", g, aggregate_groups(g, "sensitivity").float())


def ixg(model: nn.Module, x: Tensor, targets: Tensor, ctx: XAIContext | None = None) -> Explanation:
    """Input x gradient of the target logit."""
    model.eval()
    a = InputXGradient(model).attribute(x.clone().requires_grad_(True), target=targets).detach()
    return Explanation("ixg", "contribution", a, aggregate_groups(a, "contribution").float())
