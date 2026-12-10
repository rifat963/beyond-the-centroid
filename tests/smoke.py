"""Quick checks to run once PyTorch works, from the project root:  python -m tests.smoke"""
import torch

from data.synthetic_graph import GraphWalks
from eval.scores import energy_score
from eval.synthetic_metrics import evaluate
from model.ema import EMATarget, frozen_projection, momentum_at
from model.gpt import GPT, GPTConfig
from model.heads import build_head
from model.sigreg import SIGReg

torch.manual_seed(0)

# Graph: walks follow edges, mode_paths are real paths, regular graphs have in-degree b
for mode in ("random", "regular"):
    for b in (1, 2, 4, 8):
        g = GraphWalks(b, mode=mode)
        w = g.sample(16, 128, seed=1)
        assert (g.succ[w[:, :-1]] == w[:, 1:, None]).any(-1).all()
        assert all(len(set(row.tolist())) == b for row in g.succ)
        assert (g.succ != torch.arange(512)[:, None]).all()
        if mode == "regular":
            assert (g.succ.flatten().bincount(minlength=512) == b).all()
    p = GraphWalks(4, mode=mode).mode_paths(2)
    assert p.shape == (512, 16, 2)
    assert all(len(set(map(tuple, row.tolist()))) == 16 for row in p[:20])

# SIGReg: small for N(0, I), large for a shifted or collapsed distribution
sig, x = SIGReg(), torch.randn(4096, 64)
good = sig(x).item()
assert good < sig(x + 1).item() and good < sig(x * 0.1).item()

# Projection and momentum
P = frozen_projection(512)
assert torch.allclose(P.T @ P, torch.eye(64), atol=1e-5)
assert abs(momentum_at(0, 100) - 0.996) < 1e-9 and abs(momentum_at(100, 100) - 1) < 1e-9

# Energy score: the true distribution beats a point at its mean and a wrong distribution
z = torch.sign(torch.randn(2000, 1)) * torch.ones(1, 8)
true = torch.sign(torch.randn(32, 2000, 1)) * torch.ones(1, 1, 8)
es = energy_score(true, z).mean()
assert es < energy_score(torch.zeros(1, 2000, 8), z).mean()
assert es < energy_score(torch.randn(32, 2000, 8) * 3, z).mean()

# Backbone, EMA targets, all heads: shapes, finite losses, gradients, causality
cfg = GPTConfig(vocab_size=512, block_size=128, n_layer=2, d_model=64, n_head=4)
net = GPT(cfg)
ema = EMATarget(net)
ema.update(net, 0.996)
graph = GraphWalks(2)
idx = graph.sample(8, 128, seed=3)
other = idx.clone()
other[:, 64:] = (other[:, 64:] + 1) % 512
assert torch.allclose(net(idx)[:, :64], net(other)[:, :64], atol=1e-5)
ts = torch.arange(0, 120, 10)
for k in (1, 2, 4):
    assert ema.span_only(idx, ts, k).shape == ema.in_context(idx, ts, k).shape == (8, 12, 64)
h = net(idx)[:, ts].flatten(0, 1)
z = ema.span_only(idx, ts, 1).flatten(0, 1)
for arm in ("A1", "A2", "A3", "A4"):
    head = build_head(arm, cfg.d_model)
    loss = head.loss(h, z)
    assert torch.isfinite(loss)
    loss.backward(retain_graph=True)
    s = head.sample(h, 5)
    assert s.shape == (1 if arm == "A1" else 5, 96, 64) and head.mean(h).shape == (96, 64)
    res = evaluate(net, ema, head, graph, k=1, n_samples=8, n_walks=4)
    assert 0 <= res["recovery"] <= 1
    evaluate(net, ema, head, GraphWalks(1), k=1, n_samples=8, n_walks=4)
    evaluate(net, ema, head, graph, k=2, n_samples=8, n_walks=4)

# Oracle check: a sampler that returns true modes must reach the ceiling; the centroid recovers 0
class Oracle(torch.nn.Module):
    def __init__(self, centroid):
        super().__init__()
        self.centroid = centroid

    def modes(self, n):
        m = ema.encode_spans(g4.mode_paths(1))[cur]  # (P, M, D)
        return m.mean(1, keepdim=True).expand(-1, n, -1) if self.centroid else m[
            torch.arange(m.size(0))[:, None], torch.randint(m.size(1), (m.size(0), n))]

    def sample(self, h, n):
        return self.modes(n).transpose(0, 1)

    def mean(self, h):
        return ema.encode_spans(g4.mode_paths(1))[cur].mean(1)


g4 = GraphWalks(2)
w = g4.sample(64, 128, seed=10_000)
gen = torch.Generator().manual_seed(10_000)
cur = w[:, torch.randperm(127, generator=gen)[:16]].flatten()
r = evaluate(net, ema, Oracle(False), g4, k=1, chunk=10**9)
assert r["recovery"] > 0.99 and r["centroid_distance"] < 1e-3
r = evaluate(net, ema, Oracle(True), g4, k=1, chunk=10**9)
assert r["recovery"] == 0.0 and r["centroid_distance"] < 1e-3
print("all smoke checks passed")
