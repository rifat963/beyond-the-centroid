"""EXPLORATORY: why do A3 and A4 miss modes? Trains heads on a cached bank of (h, z) pairs from a frozen trunk.
Targets are fixed, so this is an optimistic setting. Not a registered result.
  python scripts/diagnose_heads.py runs/<finished synthetic run>
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import torch
import yaml

from data.synthetic_graph import GraphWalks
from eval.synthetic_metrics import evaluate, mode_spacing
from model.ema import EMATarget
from model.gpt import GPT, config_for
from model.heads import FlowHead, GaussianHead, MixtureHead

dev = "cuda"
run = Path(sys.argv[1])
c = yaml.safe_load((run / "config.yaml").read_text())
net = GPT(config_for(c["size"], c["vocab_size"], c["block_size"])).to(dev)
ema = EMATarget(net).to(dev)
s = torch.load(run / "ckpt.pt", map_location="cpu", weights_only=True)
net.load_state_dict(s["net"]); ema.load_state_dict(s["ema"])
net.eval().requires_grad_(False)
graph = GraphWalks(c["b"], graph_seed=c["graph_seed"], mode=c["graph_mode"], device=dev)
k = c["k"]
print(f"trunk {run.name} b={c['b']}", flush=True)

# bank of (h, z): many contexts for all 512 nodes
H, Z = [], []
for i in range(40):
    idx = graph.sample(512, 128, seed=7_000_000 + i)
    g = torch.Generator().manual_seed(i)
    ts = torch.randperm(127 - k, generator=g)[:16].to(dev)
    with torch.no_grad():
        H.append(net(idx[:, :-1])[:, ts].flatten(0, 1).float()); Z.append(ema.span_only(idx, ts, k).flatten(0, 1))
H, Z = torch.cat(H), torch.cat(Z)
print(f"bank {H.shape[0]:,} pairs", flush=True)
modes = ema.encode_spans(graph.mode_paths(k))
spacing = mode_spacing(graph, ema, modes, k)


def coverage(head):
    """For A3: fraction of true modes with a component mean within r, and number of distinct modes hit."""
    idx = graph.sample(32, 128, seed=123)
    with torch.no_grad():
        h = net(idx)[:, 40:60].flatten(0, 1).float(); nodes = idx[:, 40:60].flatten()
        logpi, mu, lv = head.params(h)
        d = torch.cdist(mu, modes[nodes])  # (P, K, M)
        hit = d < (0.25 * spacing[nodes])[:, None, None]
        return (f"component means within r of some mode {hit.any(2).float().mean():.2f}; modes covered by a mean "
                f"{hit.any(1).float().mean():.2f}; max weight {logpi.exp().max(1).values.mean():.2f}; "
                f"mean per-dim sd of components {torch.exp(0.5 * lv).mean():.3f}")


def train(name, head, steps, lr=1e-3, batch=4096, euler=16):
    torch.manual_seed(0)
    head = head.to(dev)
    opt = torch.optim.AdamW(head.parameters(), lr=lr)
    t = time.time()
    for step in range(steps):
        for g in opt.param_groups:
            g["lr"] = lr * min(1, (step + 1) / 200) * (0.1 + 0.9 * 0.5 * (1 + torch.cos(torch.tensor(3.14159 * step / steps)).item()))
        i = torch.randint(H.size(0), (batch,), device=dev)
        loss = head.loss(H[i], Z[i]); opt.zero_grad(); loss.backward(); opt.step()
    if hasattr(head, "vel") and euler != 16:
        orig = head.sample
        head.sample = lambda h, n, _o=orig: _o(h, n, steps=euler)
    r = evaluate(net, ema, head, graph, k, n_samples=64)
    cov = coverage(head) if isinstance(head, MixtureHead) else ""
    print(f"{name:34s} steps {steps:6d} loss {loss.item():7.3f} recovery {r['recovery']:.3f} "
          f"(1/8 {r['recovery_r0.125']:.2f}, 3/8 {r['recovery_r0.375']:.2f}) ES {r['energy_score']:.2f} {time.time() - t:.0f}s {cov}", flush=True)


d = net.config.d_model
train("A2", GaussianHead(d), 10000)
for K in (8, 16, 32, 64):
    train(f"A3 K={K}", MixtureHead(d, K=K), 10000)
train("A3 K=8 lr 3e-4", MixtureHead(d, K=8), 10000, lr=3e-4)
train("A3 K=32 30k steps", MixtureHead(d, K=32), 30000)
train("A4 base", FlowHead(d), 10000)
train("A4 base 30k", FlowHead(d), 30000)
train("A4 big (ctx 512, hidden 1024)", FlowHead(d, ctx=512, hidden=1024), 10000)
train("A4 big 30k", FlowHead(d, ctx=512, hidden=1024), 30000)
train("A4 big 30k, 64 Euler steps", FlowHead(d, ctx=512, hidden=1024), 30000, euler=64)
print("DIAG_FINISHED", flush=True)
