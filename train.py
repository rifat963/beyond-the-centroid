"""One entry point for all arms. UNTESTED until Gate 0 passes. Run from the project root:

  python train.py --config configs/synthetic.yaml arm=A1 b=8 seed=0
  python train.py --resume runs/<run directory>

Anything in the yaml can be overridden with key=value. A run estimated at more than 1 hour stops
after step 50 unless --approved is given (CLAUDE.md section 8, rules 1 and 2).
"""
import argparse
import json
import math
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import torch
import yaml

from data.synthetic_graph import GraphWalks
from eval.scores import effective_rank
from eval.synthetic_metrics import evaluate
from model.ema import EMATarget, momentum_at
from model.gpt import GPT, config_for
from model.heads import build_head
from model.sigreg import SIGReg

BENCH = (20, 50)  # steps used to measure speed (the first ones include compilation)


# ---------- data: every batch is a pure function of (seed, step, micro), so resuming is exact ----------

class SyntheticData:
    def __init__(self, c, device):
        self.c = c
        self.graph = GraphWalks(c["b"], graph_seed=c["graph_seed"], mode=c["graph_mode"], device=device)

    def batch(self, seed):
        return self.graph.sample(self.c["batch_size"], self.c["block_size"], seed=seed)

    def val_batches(self):
        for i in range(self.c["val_batches"]):
            yield self.graph.sample(self.c["batch_size"], self.c["block_size"], seed=20_000 + i)


class BinData:
    """uint16 shards written by data/prepare_*.py in <data_dir>/train and <data_dir>/val."""

    def __init__(self, c, device):
        import numpy as np
        self.np, self.c, self.device = np, c, device
        self.shards = {s: [np.memmap(p, dtype=np.uint16, mode="r")
                           for p in sorted(Path(c["data_dir"]).expanduser().joinpath(s).glob("*.bin"))]
                       for s in ("train", "val")}
        assert self.shards["train"] and self.shards["val"], f"no .bin shards in {c['data_dir']}"

    def _crop(self, shard, start):
        x = shard[start : start + self.c["block_size"] + 1].astype(self.np.int64)
        return torch.from_numpy(x)

    def batch(self, seed):
        g = torch.Generator().manual_seed(seed)
        weights = torch.tensor([float(len(s)) for s in self.shards["train"]])
        which = torch.multinomial(weights, self.c["batch_size"], replacement=True, generator=g)
        rows = []
        for i in which.tolist():
            shard = self.shards["train"][i]
            start = torch.randint(len(shard) - self.c["block_size"] - 1, (1,), generator=g).item()
            rows.append(self._crop(shard, start))
        return torch.stack(rows).to(self.device, non_blocking=True)

    def val_batches(self):
        """Fixed, non-overlapping windows from the start of the val shards."""
        L, B, n = self.c["block_size"] + 1, self.c["batch_size"], 0
        rows = []
        for shard in self.shards["val"]:
            for start in range(0, len(shard) - L, L):
                rows.append(self._crop(shard, start))
                if len(rows) == B:
                    yield torch.stack(rows).to(self.device)
                    rows, n = [], n + 1
                    if n == self.c["val_batches"]:
                        return


def data_seed(c, step, micro):
    return (c["seed"] + 1) * 10**9 + step * 1000 + micro  # far from the eval seeds (10_000, 20_000...)


# ---------- helpers ----------

def lr_at(c, step, total):
    if step < c["warmup"]:
        return c["lr"] * (step + 1) / c["warmup"]
    p = (step - c["warmup"]) / max(1, total - c["warmup"])
    return c["lr"] * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(p, 1.0))))


def latent_positions(T, k, n_pos, seed, device):
    """Random times t with t + k inside the sequence, shared by the whole batch."""
    g = torch.Generator().manual_seed(seed)
    return torch.randperm(T - k, generator=g)[:n_pos].sort().values.to(device)


def grad_cosine(loss_a, loss_b, params):
    ga = torch.autograd.grad(loss_a, params, retain_graph=True, allow_unused=True)
    gb = torch.autograd.grad(loss_b, params, retain_graph=True, allow_unused=True)
    dot = aa = bb = 0.0
    for a, b in zip(ga, gb):
        if a is not None and b is not None:
            dot += (a * b).sum()
        aa += 0.0 if a is None else a.square().sum()
        bb += 0.0 if b is None else b.square().sum()
    return (dot / (aa * bb).sqrt().clamp(min=1e-12)).item()


@torch.no_grad()
def validate(net, data, c, autocast):
    net.eval()
    losses, hidden = [], []
    for seq in data.val_batches():
        with autocast():
            h = net(seq[:, :-1])
        losses.append(net.ntp_loss(h, seq[:, 1:]).item())
        hidden.append(h[:, :: max(1, h.size(1) // 8)].flatten(0, 1).float())
    net.train()
    return {"val_ntp": sum(losses) / len(losses),
            "hidden_rank": effective_rank(torch.cat(hidden)[:8192]).item()}


def final_metrics(net, ema, head, data, c, autocast):
    out = validate(net, data, c, autocast)
    out["val_perplexity"] = math.exp(min(out["val_ntp"], 50))
    if c["data"] == "synthetic" and head is not None and c["target"] == "span_only":
        net.eval()
        out.update(evaluate(net, ema, head, data.graph, c["k"], n_samples=c["n_samples"],
                            length=c["block_size"]))
        net.train()
    return out


@torch.no_grad()
def mixture_stats(head, h):
    logpi = head.params(h)[0]
    use = logpi.exp().mean(0)
    return {"mix_entropy": -(logpi.exp() * logpi).sum(-1).mean().item(), "mix_usage": use.tolist()}


def make_run_dir(c):
    """runs/{phase}_{size}_{arm}_{lambda}_{seed}_{date}; phase and arm carry b, k, target and K."""
    phase = f"{c['phase']}-b{c['b']}-k{c['k']}" if c["data"] == "synthetic" else c["phase"]
    if c["target"] != "span_only":
        phase += "-" + c["target"].replace("_", "")
    arm = f"A3K{c['K']}" if c["arm"] == "A3" else c["arm"]
    name = f"{phase}_{c['size']}_{arm}_{c['lam']}_{c['seed']}_{datetime.now():%Y%m%d-%H%M%S}"
    d = Path("runs") / name
    d.mkdir(parents=True, exist_ok=False)  # never overwrite
    (d / "config.yaml").write_text(yaml.safe_dump(c))
    return d


def save_checkpoint(path, **state):
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)  # atomic: a crash never leaves a half-written checkpoint


# ---------- main ----------

def as_number(v):
    # PyYAML reads "3e-05" (no dot) as a string, not a float (bug found 2026-11-27, NOTES).
    if isinstance(v, str):
        try:
            return float(v)
        except ValueError:
            pass
    return v


def load_config(args):
    if args.resume:
        c = yaml.safe_load(Path(args.resume, "config.yaml").read_text())
        return {k: as_number(v) for k, v in c.items()}, Path(args.resume)
    c = yaml.safe_load(Path(args.config).read_text())
    for item in args.overrides:
        key, value = item.split("=", 1)
        assert key in c, f"unknown config key: {key}"
        c[key] = yaml.safe_load(value)
    return {k: as_number(v) for k, v in c.items()}, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--resume")
    ap.add_argument("--approved", action="store_true", help="allow a run estimated at over 1 hour")
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args()
    assert bool(args.config) != bool(args.resume), "give exactly one of --config, --resume"

    c, run = load_config(args)
    if run is None:
        run = make_run_dir(c)
    assert not (run / "DONE").exists(), "this run is finished"

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_float32_matmul_precision("high")
    # grad_cosine backpropagates twice through the compiled trunk; buffer donation forbids that
    import torch._functorch.config as functorch_config
    functorch_config.donated_buffer = False

    def autocast():
        return torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda")

    # Same seed -> same backbone init and same batches for every arm
    torch.manual_seed(c["seed"])
    net = GPT(config_for(c["size"], c["vocab_size"], c["block_size"])).to(device)
    ema = EMATarget(net).to(device)
    # Head sizes: missing keys mean the planned heads (all runs before H2b)
    head = build_head(c["arm"], net.config.d_model, K=c["K"], hidden=c.get("head_hidden"),
                      flow_ctx=c.get("flow_ctx", 256), flow_hidden=c.get("flow_hidden", 512),
                      euler_steps=c.get("euler_steps", 16))
    head = head.to(device) if head is not None else None
    use_sigreg = c["arm"] != "A0"
    sigreg = SIGReg().to(device)
    data = (SyntheticData if c["data"] == "synthetic" else BinData)(c, device)

    params = list(net.parameters()) + (list(head.parameters()) if head else [])
    opt = torch.optim.AdamW(
        [{"params": [p for p in params if p.dim() >= 2], "weight_decay": c["weight_decay"]},
         {"params": [p for p in params if p.dim() < 2], "weight_decay": 0.0}],
        lr=c["lr"], betas=(0.9, 0.95), fused=device == "cuda")

    per_step = c["batch_size"] * c["grad_accum"] * c["block_size"]
    total = c["max_steps"] or math.ceil(c["max_tokens"] / per_step)
    step = 0
    ckpt = run / "ckpt.pt"
    if args.resume and ckpt.exists():
        s = torch.load(ckpt, map_location="cpu", weights_only=True)
        net.load_state_dict(s["net"]); ema.load_state_dict(s["ema"]); opt.load_state_dict(s["opt"])
        if head is not None:
            head.load_state_dict(s["head"])
        torch.set_rng_state(s["rng_cpu"])
        if device == "cuda":
            torch.cuda.set_rng_state(s["rng_cuda"])
        step = s["step"]
    start_step = step

    fwd = torch.compile(net) if c["compile"] and device == "cuda" else net
    trunk = list(net.parameters())
    log = open(run / "log.jsonl", "a", buffering=1)
    emit = lambda d: log.write(json.dumps(d) + "\n")
    emit({"event": "start", "step": step, "total": total, "device": device, "torch": torch.__version__})

    def checkpoint():
        save_checkpoint(ckpt, net=net.state_dict(), ema=ema.state_dict(), opt=opt.state_dict(),
                        head=head.state_dict() if head is not None else None, step=step,
                        rng_cpu=torch.get_rng_state(),
                        rng_cuda=torch.cuda.get_rng_state() if device == "cuda" else torch.empty(0, dtype=torch.uint8))

    last_save, t_bench, t_log, log_from = time.time(), None, time.time(), step
    while step < total:
        for group in opt.param_groups:
            group["lr"] = lr_at(c, step, total)
        logged = {}
        for micro in range(c["grad_accum"]):
            seed = data_seed(c, step, micro)
            seq = data.batch(seed)
            x, y = seq[:, :-1], seq[:, 1:]
            with autocast():
                h = fwd(x)
                ntp = net.ntp_loss(h, y)
                loss, latent = ntp, None
                if head is not None:
                    ts = latent_positions(x.size(1), c["k"], c["n_pos"], seed, device)
                    z = getattr(ema, c["target"])(x, ts, c["k"]).flatten(0, 1)
                    h_sel = h[:, ts].flatten(0, 1)
                    latent = head.loss(h_sel, z)
                    loss = loss + c["lam"] * latent
                if use_sigreg:
                    # "trunk" (plan default): full width d. "proj": h through the frozen 64-d projection P
                    # that the targets use (check of 2026-11-26, REVIEW item 2a).
                    sig = sigreg(h.float() @ ema.P if c.get("sigreg_on", "trunk") == "proj" else h)
                    loss = loss + c["mu"] * sig
            if not torch.isfinite(loss):
                emit({"event": "non_finite_loss", "step": step})
                raise RuntimeError(f"non-finite loss at step {step}")
            if micro == 0:
                logged["ntp"] = ntp.item()
                if latent is not None:
                    logged["latent"] = latent.item()
                if use_sigreg:
                    logged["sigreg"] = sig.item()
                if latent is not None and step % c["diag_every"] == 0:
                    logged["grad_cos"] = grad_cosine(latent, ntp, trunk)
                    if c["arm"] == "A3":
                        logged.update(mixture_stats(head, h_sel.float()))
            (loss / c["grad_accum"]).backward()
        logged["grad_norm"] = torch.nn.utils.clip_grad_norm_(params, c["grad_clip"]).item()
        opt.step()
        opt.zero_grad(set_to_none=True)
        ema.update(net, momentum_at(step, total))
        step += 1
        done_here = step - start_step

        if done_here == BENCH[0]:
            t_bench = time.time()
        if done_here == BENCH[1]:
            tok_s = per_step * (BENCH[1] - BENCH[0]) / (time.time() - t_bench)
            eta_h = (total - step) * per_step / tok_s / 3600
            print(f"{tok_s:,.0f} tokens/s; about {eta_h:.2f} h for the remaining {total - step} steps")
            emit({"event": "benchmark", "step": step, "tokens_per_s": tok_s, "eta_hours": eta_h})
            if eta_h > 1 and not args.approved:
                checkpoint()
                print(f"Over 1 hour: stopped for approval. Continue with --resume {run} --approved")
                sys.exit(2)

        if step % c["log_every"] == 0 or step == total or "grad_cos" in logged:
            logged.update(step=step, lr=opt.param_groups[0]["lr"],
                          tokens_per_s=per_step * (step - log_from) / (time.time() - t_log))
            emit(logged)
            t_log, log_from = time.time(), step
        if step % c["eval_every"] == 0 and step < total:
            emit({"event": "eval", "step": step, **final_metrics(net, ema, head, data, c, autocast)})
        if time.time() - last_save > 60 * c["ckpt_minutes"]:
            checkpoint()
            last_save = time.time()

    checkpoint()
    result = final_metrics(net, ema, head, data, c, autocast)
    if device == "cuda":
        result["peak_vram_gib"] = torch.cuda.max_memory_allocated() / 2**30
    emit({"event": "final", "step": step, **result})
    (run / "final.json").write_text(json.dumps(result, indent=1))
    keys = ("val_ntp", "recovery", "centroid_distance", "energy_score", "hidden_rank")
    summary = ", ".join(f"{m}={result[m]:.4f}" for m in keys if m in result)
    cfg = " ".join(f"{m}={c[m]}" for m in ("data", "size", "arm", "K", "b", "k", "target", "lam", "mu", "seed"))
    with open("RESULTS.md", "a") as f:
        f.write(f"- {datetime.now():%Y-%m-%d %H:%M} | {cfg} | {summary} | {run.as_posix()}\n")
    (run / "DONE").touch()
    print("done:", summary)


if __name__ == "__main__":
    main()
