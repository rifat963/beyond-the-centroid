"""Mode recovery and centroid distance on graph walks (CLAUDE.md section 7). UNTESTED until Gate 0.

Only for span_only targets: there the mode embeddings of a node do not depend on the walk so far.
"""
import torch

from eval.scores import effective_rank, energy_score, target_scale

FRACTIONS = (1 / 8, 1 / 4, 3 / 8)  # r as a fraction of the smallest mode distance; 1/4 is the main one


def min_offdiag(x):
    """x (P, M, D) -> (P,): smallest distance between two different rows."""
    d = torch.cdist(x, x)
    eye = torch.eye(x.size(1), dtype=torch.bool, device=x.device)
    return d.masked_fill(eye, float("inf")).flatten(1).min(1).values


def mode_spacing(graph, ema, modes, k):
    """Per-node distance that r is a fraction of. modes: (N, M, D)."""
    if modes.size(1) > 1:
        return min_offdiag(modes)
    assert k == 1, "b = 1 is only defined for k = 1"
    nodes = torch.arange(graph.n_nodes, device=modes.device).view(-1, 1)
    z_nodes = ema.encode_spans(nodes)  # embedding of every node
    d = torch.cdist(z_nodes, z_nodes).fill_diagonal_(float("inf"))
    return d.min(1).values[graph.succ[:, 0]]  # nearest other node to the true successor


@torch.no_grad()
def evaluate(backbone, ema, head, graph, k, n_samples=64, n_walks=64, length=128,
             n_pos=16, seed=10_000, chunk=256):
    """Returns a dict of metrics. Positions: n_pos random times in each walk."""
    idx = graph.sample(n_walks, length, seed=seed)
    g = torch.Generator().manual_seed(seed)
    ts = torch.randperm(length - k, generator=g)[:n_pos].to(idx.device)
    h = backbone(idx)[:, ts].flatten(0, 1).float()  # (P, d)
    nodes = idx[:, ts].flatten()
    z = ema.span_only(idx, ts, k).flatten(0, 1)  # (P, D): the continuations that occurred
    s = target_scale(z)

    modes = ema.encode_spans(graph.mode_paths(k))  # (N, M, D)
    spacing = mode_spacing(graph, ema, modes, k)  # (N,)
    M = modes.size(1)

    rec = {f: [] for f in FRACTIONS}
    centroid, energy, nearest_mode, spread, radius, n_drawn = [], [], [], [], [], None
    for i in range(0, h.size(0), chunk):
        hb, nb, zb = h[i : i + chunk], nodes[i : i + chunk], z[i : i + chunk]
        x = head.sample(hb, n_samples)  # (n, p, D)
        n_drawn = x.size(0)
        m = modes[nb]
        nearest = torch.cdist(m, x.transpose(0, 1)).min(-1).values  # (p, M)
        for f in FRACTIONS:
            r = (f * spacing[nb]).unsqueeze(1)
            rec[f].append((nearest < r).float().mean(1))
        pred = head.mean(hb)
        centroid.append((pred - m.mean(1)).norm(dim=-1) / s)
        nearest_mode.append(torch.cdist(pred.unsqueeze(1), m).squeeze(1).min(-1).values / s)
        spread.append((m - m.mean(1, keepdim=True)).norm(dim=-1).mean(1) / s)  # 0 when b = 1
        radius.append(0.25 * spacing[nb] / s)
        energy.append(energy_score(x, zb) / s)

    out = {f"recovery_r{f:g}": torch.cat(v).mean().item() for f, v in rec.items()}
    out["recovery"] = out["recovery_r0.25"]
    out["recovery_ceiling"] = 1 - (1 - 1 / M) ** n_drawn  # perfect sampler; not meaningful for A1
    out["centroid_distance"] = torch.cat(centroid).mean().item()
    out["nearest_mode_distance"] = torch.cat(nearest_mode).mean().item()
    out["mode_spread"] = torch.cat(spread).mean().item()  # mean distance of the modes from their centroid
    out["radius"] = torch.cat(radius).mean().item()
    out["energy_score"] = torch.cat(energy).mean().item()
    out["target_scale"] = s.item()
    out["target_rank"] = effective_rank(z).item()
    out["n_modes"] = M
    return out
