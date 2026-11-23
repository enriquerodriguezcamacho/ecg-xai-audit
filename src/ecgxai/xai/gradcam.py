"""1D Grad-CAM (Selvaraju et al. 2017) on the last convolutional block, upsampled linearly to T (captum)."""

from captum.attr import LayerAttribution, LayerGradCam
from torch import Tensor, nn

from ecgxai.leads import GROUPS
from ecgxai.xai.base import Explanation, XAIContext


def _last_conv_block(model: nn.Module) -> nn.Module:
    inner = getattr(model, "model", model)  # NormalizedModel / LeadSubsetModel wrap the architecture
    return inner.last_conv_block


def gradcam1d(model: nn.Module, x: Tensor, targets: Tensor, ctx: XAIContext | None = None) -> Explanation:
    """Temporal map (N, 1, T); no lead axis, so group_time repeats it over the 7 groups."""
    model.eval()
    cam = LayerGradCam(model, _last_conv_block(model)).attribute(x, target=targets).detach()  # (N, 1, T')
    native = LayerAttribution.interpolate(cam, (x.shape[-1],), interpolate_mode="linear")
    return Explanation("gradcam1d", "temporal", native, native.expand(-1, len(GROUPS), -1).float().contiguous())
