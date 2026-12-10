"""SIGReg: sliced Epps-Pulley test pushing hidden states toward N(0, I). UNTESTED until Gate 0.

Short re-implementation of the statistic in the official LeJEPA code (class SIGReg in MINIMAL.md,
EppsPulley in lejepa/univariate/epps_pulley.py), github.com/galilai-group/lejepa, commit
c293d291ca87cd4fddee9d3fffe4e914c7272052, licensed CC BY-NC 4.0 (non-commercial, attribution).
Differences from the official version: no distributed reduction, and at most max_samples rows
are used because a (tokens x slices x knots) tensor is large for language batches.
"""
import torch
import torch.nn as nn


class SIGReg(nn.Module):
    def __init__(self, n_slices=256, knots=17, t_max=3.0, max_samples=4096):
        super().__init__()
        self.n_slices, self.max_samples = n_slices, max_samples
        t = torch.linspace(0, t_max, knots)
        dt = t_max / (knots - 1)
        w = torch.full((knots,), 2 * dt)  # trapezoid on [0, t_max], doubled by symmetry
        w[0] = w[-1] = dt
        phi = torch.exp(-t.square() / 2)  # characteristic function of N(0, 1)
        self.register_buffer("t", t)
        self.register_buffer("phi", phi)
        self.register_buffer("w", w * phi)

    def forward(self, h):
        """h: (..., d) hidden states -> scalar."""
        x = h.reshape(-1, h.size(-1)).float()
        if x.size(0) > self.max_samples:
            x = x[torch.randperm(x.size(0), device=x.device)[: self.max_samples]]
        with torch.autocast(device_type=x.device.type, enabled=False):
            with torch.no_grad():
                A = torch.randn(x.size(1), self.n_slices, device=x.device)
                A = A / A.norm(dim=0, keepdim=True)
            xt = (x @ A).unsqueeze(-1) * self.t  # (N, slices, knots)
            err = (xt.cos().mean(0) - self.phi).square() + xt.sin().mean(0).square()
            return ((err @ self.w) * x.size(0)).mean()
