"""Scores shared by the synthetic and real-text evaluations (CLAUDE.md section 7). UNTESTED."""
import math

import torch


def energy_score(samples, z):
    """samples (n, P, D), z (P, D) -> (P,). Unbiased form. n = 1 gives the plain distance (A1)."""
    n = samples.size(0)
    x = samples.transpose(0, 1).float()  # (P, n, D)
    first = (x - z.unsqueeze(1)).norm(dim=-1).mean(1)
    if n == 1:
        return first
    pair = torch.cdist(x, x, compute_mode="donot_use_mm_for_euclid_dist").sum((1, 2)) / (n * (n - 1))
    return first - 0.5 * pair


def best_of_n(samples, z):
    """Smallest distance from any sample to z, (P,). Favors sampling arms: secondary only."""
    return (samples - z.unsqueeze(0)).norm(dim=-1).min(0).values


def target_scale(z):
    """s = sqrt(tr Cov(z) / D) over all targets z (P, D) of one evaluation set."""
    return (z.var(0, unbiased=True).sum() / z.size(1)).sqrt()


def normalized_nll(nll, s, D=64):
    """NLL of z / s: subtract the log-Jacobian D * log s."""
    return nll - D * math.log(float(s))


def effective_rank(x):
    """exp(entropy) of the normalized covariance eigenvalues of x (P, D)."""
    x = x.float() - x.float().mean(0)
    lam = torch.linalg.eigvalsh(x.T @ x / (x.size(0) - 1)).clamp(min=0)
    p = lam / lam.sum()
    return torch.exp(-(p * p.clamp(min=1e-12).log()).sum())
