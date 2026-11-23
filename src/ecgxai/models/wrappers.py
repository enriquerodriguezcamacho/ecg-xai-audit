"""Wrappers so that every model and explainer takes mV (SPEC §2.5, §4)."""

import torch
from torch import Tensor, nn

from ecgxai.data.normalization import Normalizer
from ecgxai.leads import INDEPENDENT, LEADS, from_independent, to_independent


class NormalizedModel(nn.Module):
    """forward(x_mV (N, 12, T)) -> logits (N, C); per-lead z-score as frozen buffers ``mu``, ``sigma`` (12,)."""

    def __init__(self, model: nn.Module, normalizer: Normalizer) -> None:
        super().__init__()
        self.model = model
        self.register_buffer("mu", torch.as_tensor(normalizer.mu, dtype=torch.float32)[:, None])
        self.register_buffer("sigma", torch.as_tensor(normalizer.sigma, dtype=torch.float32)[:, None])
        self.fitted_on = normalizer.fitted_on

    def normalize(self, x: Tensor) -> Tensor:
        return (x - self.mu.to(x.dtype)) / self.sigma.to(x.dtype)

    def forward(self, x: Tensor) -> Tensor:
        return self.model(self.normalize(x))


class LeadSubsetModel(NormalizedModel):
    """forward(x_mV (N, 12, T)) -> logits of a model trained on a subset of the independent leads (selected by name)."""

    def __init__(self, model: nn.Module, leads: tuple[str, ...], normalizer: Normalizer) -> None:
        bad = [lead for lead in leads if lead not in INDEPENDENT]
        if bad:
            raise ValueError(f"lead subsets are chosen among INDEPENDENT leads; got {bad}")
        super().__init__(model, normalizer)
        self.leads = tuple(leads)
        self.register_buffer("idx", torch.tensor([LEADS.index(lead) for lead in leads]), persistent=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.model(self.normalize(x)[:, self.idx])


class IndependentInputWrapper(nn.Module):
    """forward(u (N, 8, T)) -> logits of ``model`` on x = x0 + from_independent(u - u0), u0 = to_independent(x0).

    The original record (including its limb-identity residual) is reproduced exactly when u == u0, and the map is
    differentiable everywhere (unlike ``propagate_delta``, whose ``torch.where`` has zero gradient at du = 0).
    """

    def __init__(self, model: nn.Module, x0: Tensor) -> None:
        super().__init__()
        self.model = model
        self.register_buffer("x0", x0.detach().clone(), persistent=False)

    def forward(self, u: Tensor) -> Tensor:
        """u (k*N, 8, T): captum stacks k copies of the batch (IG steps, noise samples), so x0 is tiled k times."""
        n = self.x0.shape[0]
        if u.shape[0] % n:
            raise ValueError(f"batch {u.shape[0]} is not a multiple of the wrapped batch {n}")
        x0 = self.x0.repeat(u.shape[0] // n, 1, 1)
        return self.model(x0 + from_independent(u - to_independent(x0)))
