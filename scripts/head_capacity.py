"""EXPLORATORY quick test, not a registered result: freeze a trained trunk and its EMA targets, train only the
predictor head, and see whether it can recover the modes. Optimistic: the targets do not move.
  python scripts/head_capacity.py runs/<finished run> --steps 10000
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import torch
import yaml

from data.synthetic_graph import GraphWalks
from eval.synthetic_metrics import evaluate
from model.ema import EMATarget
from model.gpt import GPT, config_for
from model.heads import build_head
from train import lr_at

ap = argparse.ArgumentParser()
ap.add_argument("run")
ap.add_argument("--steps", type=int, default=10000)
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--arms", default="A2,A3,A4")
args = ap.parse_args()

run = Path(args.run)
c = yaml.safe_load((run / "config.yaml").read_text())
dev = "cuda"
net = GPT(config_for(c["size"], c["vocab_size"], c["block_size"])).to(dev)
ema = EMATarget(net).to(dev)
s = torch.load(run / "ckpt.pt", map_location="cpu", weights_only=True)
net.load_state_dict(s["net"]); ema.load_state_dict(s["ema"])
net.eval().requires_grad_(False)
graph = GraphWalks(c["b"], graph_seed=c["graph_seed"], mode=c["graph_mode"], device=dev)
print(f"trunk: {run.name}, b={c['b']}, k={c['k']}", flush=True)
for arm in args.arms.split(","):
    torch.manual_seed(0)
    head = build_head(arm, net.config.d_model, K=8).to(dev)
    opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=0.0)
    cfg = dict(lr=args.lr, warmup=200)
    t = time.time()
    for step in range(args.steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(cfg, step, args.steps)
        with torch.no_grad():
            idx = graph.sample(64, 128, seed=5_000_000 + step)
            gen = torch.Generator().manual_seed(step)
            ts = torch.randperm(127 - c["k"], generator=gen)[:32].to(dev)
            h = net(idx[:, :-1])[:, ts].flatten(0, 1).float()
            z = ema.span_only(idx, ts, c["k"]).flatten(0, 1)
        loss = head.loss(h, z)
        opt.zero_grad(); loss.backward(); opt.step()
        if (step + 1) % (args.steps // 5) == 0:
            r = evaluate(net, ema, head, graph, c["k"], n_samples=64)
            print(f"{arm} step {step + 1:6d} loss {loss.item():7.3f} recovery {r['recovery']:.3f} "
                  f"(1/8 {r['recovery_r0.125']:.2f}, 3/8 {r['recovery_r0.375']:.2f}) centroid {r['centroid_distance']:.2f} "
                  f"ES {r['energy_score']:.2f}  {time.time() - t:.0f}s", flush=True)
