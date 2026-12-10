"""Predictor heads A1-A4. All take h (P, d) and target z (P, D), D = 64. UNTESTED until Gate 0.

Every loss is divided by D, so that the same lambda grid means a similar thing for every arm.
Interface:  loss(h, z) -> scalar   sample(h, n) -> (n, P, D)   mean(h) -> (P, D)
            nll(h, z) -> (P,) in nats, only A2 and A3
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

LOGVAR_MIN, LOGVAR_MAX = -7.0, 5.0


def mlp(d_in, d_out, hidden):
    return nn.Sequential(nn.Linear(d_in, hidden), nn.GELU(), nn.Linear(hidden, d_out))


def gaussian_logp(z, mu, logvar):
    """Log density of a diagonal Gaussian, summed over the last dimension."""
    return -0.5 * (math.log(2 * math.pi) + logvar + (z - mu).square() * torch.exp(-logvar)).sum(-1)


class PointHead(nn.Module):  # A1
    def __init__(self, d, D=64, hidden=None):
        super().__init__()
        self.net = mlp(d, D, hidden or d)

    def loss(self, h, z):
        return F.mse_loss(self.net(h).float(), z.detach())

    def mean(self, h):
        return self.net(h).float()

    def sample(self, h, n=1):
        return self.mean(h).unsqueeze(0)  # a point mass: one "sample"


class GaussianHead(nn.Module):  # A2
    def __init__(self, d, D=64, hidden=None):
        super().__init__()
        self.D = D
        self.net = mlp(d, 2 * D, hidden or d)

    def params(self, h):
        mu, logvar = self.net(h).float().chunk(2, dim=-1)
        return mu, logvar.clamp(LOGVAR_MIN, LOGVAR_MAX)

    def nll(self, h, z):
        return -gaussian_logp(z.detach(), *self.params(h))

    def loss(self, h, z):
        return self.nll(h, z).mean() / self.D

    def mean(self, h):
        return self.params(h)[0]

    def sample(self, h, n):
        mu, logvar = self.params(h)
        return mu + torch.exp(0.5 * logvar) * torch.randn(n, *mu.shape, device=mu.device)


class MixtureHead(nn.Module):  # A3
    def __init__(self, d, D=64, K=8, hidden=None):
        super().__init__()
        self.D, self.K = D, K
        self.net = mlp(d, K * (2 * D + 1), hidden or d)

    def params(self, h):
        out = self.net(h).float()
        logits, rest = out[..., : self.K], out[..., self.K :]
        mu, logvar = rest.view(-1, self.K, 2 * self.D).chunk(2, dim=-1)  # (P, K, D) each
        return F.log_softmax(logits, dim=-1), mu, logvar.clamp(LOGVAR_MIN, LOGVAR_MAX)

    def nll(self, h, z):
        logpi, mu, logvar = self.params(h)
        return -torch.logsumexp(logpi + gaussian_logp(z.detach().unsqueeze(1), mu, logvar), dim=-1)

    def loss(self, h, z):
        return self.nll(h, z).mean() / self.D

    def mean(self, h):
        logpi, mu, _ = self.params(h)
        return (logpi.exp().unsqueeze(-1) * mu).sum(1)

    def sample(self, h, n):
        logpi, mu, logvar = self.params(h)
        comp = torch.distributions.Categorical(logits=logpi).sample((n,))  # (n, P)
        pick = comp[..., None, None].expand(-1, -1, 1, self.D)
        mu = mu.unsqueeze(0).expand(n, -1, -1, -1).gather(2, pick).squeeze(2)
        logvar = logvar.unsqueeze(0).expand(n, -1, -1, -1).gather(2, pick).squeeze(2)
        return mu + torch.exp(0.5 * logvar) * torch.randn_like(mu)


class FlowHead(nn.Module):  # A4
    """Conditional flow matching; sampling is Euler with `steps` steps (16 in the plan)."""

    def __init__(self, d, D=64, ctx=256, hidden=512, n_freq=16, steps=16):
        super().__init__()
        self.D, self.steps = D, steps
        self.ctx = mlp(d, ctx, d)
        self.register_buffer("freq", 2 * math.pi * torch.arange(1, n_freq + 1))
        self.vel = nn.Sequential(
            nn.Linear(D + ctx + 2 * n_freq, hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, D),
        )

    def velocity(self, z_tau, tau, c):
        """z_tau (..., D), tau (..., 1), c (..., ctx)."""
        feats = torch.cat([torch.sin(tau * self.freq), torch.cos(tau * self.freq)], dim=-1)
        return self.vel(torch.cat([z_tau, c, feats], dim=-1)).float()

    def loss(self, h, z):
        z = z.detach()
        z0 = torch.randn_like(z)
        tau = torch.rand(z.size(0), 1, device=z.device)
        z_tau = (1 - tau) * z0 + tau * z
        return F.mse_loss(self.velocity(z_tau, tau, self.ctx(h)), z - z0)

    @torch.no_grad()
    def sample(self, h, n, steps=None):
        steps = steps or self.steps
        c = self.ctx(h).unsqueeze(0).expand(n, -1, -1)
        x = torch.randn(n, h.size(0), self.D, device=h.device)
        for i in range(steps):
            tau = torch.full((n, h.size(0), 1), i / steps, device=h.device)
            x = x + self.velocity(x, tau, c) / steps
        return x

    def mean(self, h, n=1024):
        return self.sample(h, n).mean(0)  # no closed form; 64 samples would be too noisy


def build_head(arm, d, D=64, K=8, hidden=None, flow_ctx=256, flow_hidden=512, euler_steps=16):
    """arm in {"A0", "A0s", "A1", "A2", "A3", "A4"}; A0 and A0s have no latent head.
    hidden: MLP width of A1-A3 (None = d, the plan). flow_*: A4 sizes (defaults = the plan). H2b uses larger values."""
    if arm in ("A0", "A0s"):
        return None
    if arm == "A3":
        return MixtureHead(d, D, K, hidden)
    if arm == "A4":
        return FlowHead(d, D, ctx=flow_ctx, hidden=flow_hidden, steps=euler_steps)
    return {"A1": PointHead, "A2": GaussianHead}[arm](d, D, hidden)
