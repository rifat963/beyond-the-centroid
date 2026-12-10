"""EMA target encoder plus the frozen projection P (d -> 64). UNTESTED until Gate 0 passes."""
import copy
import math

import torch
import torch.nn as nn


def momentum_at(step, total_steps, start=0.996):
    """Cosine schedule from `start` to 1.0."""
    progress = min(step / max(total_steps, 1), 1.0)
    return 1.0 - (1.0 - start) * (math.cos(math.pi * progress) + 1) / 2


def frozen_projection(d, out=64, seed=1234):
    """d x out matrix with orthonormal columns. Same seed for every arm (fix 2)."""
    g = torch.Generator().manual_seed(seed)
    q, _ = torch.linalg.qr(torch.randn(d, out, generator=g))
    return q


class EMATarget(nn.Module):
    """Pass the plain backbone, not a torch.compile wrapper."""

    def __init__(self, backbone, out=64, proj_seed=1234):
        super().__init__()
        self.net = copy.deepcopy(backbone).eval().requires_grad_(False)
        self.register_buffer("P", frozen_projection(backbone.config.d_model, out, proj_seed))

    @torch.no_grad()
    def update(self, backbone, momentum):
        for p_ema, p in zip(self.net.parameters(), backbone.parameters()):
            p_ema.lerp_(p.detach().to(p_ema.dtype), 1 - momentum)

    @torch.no_grad()
    def encode_spans(self, spans):
        """spans: (..., k) tokens -> (..., 64). The span is encoded on its own and mean-pooled."""
        h = self.net(spans.reshape(-1, spans.size(-1)))
        z = h.float().mean(1) @ self.P
        return z.view(*spans.shape[:-1], -1)

    @torch.no_grad()
    def span_only(self, idx, ts, k):
        """Targets for positions ts (1-D): tokens ts+1 .. ts+k. Returns (B, len(ts), 64)."""
        offsets = ts[:, None] + 1 + torch.arange(k, device=idx.device)
        return self.encode_spans(idx[:, offsets])

    @torch.no_grad()
    def in_context(self, idx, ts, k):
        """EMA hidden state at ts + k in the full sequence. Returns (B, len(ts), 64)."""
        return self.net(idx)[:, ts + k].float() @ self.P
