"""Headline figure (CLAUDE.md section 7): latent prediction scores by reference-model entropy decile, FineWeb-Edu test split.

Three steps, run inside Ubuntu from the project root:
  python -m eval.entropy_buckets qwen    --out ~/btc-data/entropy      # once: Qwen entropies, cached (GPU, about 20 min)
  python -m eval.entropy_buckets latent  runs/<run> --out ~/btc-data/entropy   # per run: scores at every evaluated position
  python -m eval.entropy_buckets table   runs/<run> [runs/<run> ...] --out ~/btc-data/entropy

Documents: the first N_DOCS of test.jsonl (fixed order), each cut to its first block_size GPT-2 tokens at a clean UTF-8
boundary. Every arm, seed and size sees the same windows and the same positions (every STRIDE-th position).
Position t predicts the span of GPT-2 tokens t+1 .. t+k. The span covers bytes [s, e) of the window.
Alignment: a position is kept only if s and e are token boundaries for Qwen too (GPT-2 boundaries hold by construction).
Span entropy = sum of Qwen's predictive entropies (nats) over the Qwen tokens inside [s, e). Next-token entropy = Qwen's
entropy for the Qwen token that starts at s. The fraction of positions kept is reported.
Scores are divided by the run's target scale s (section 7); NLL is reported as NLL(z) - 64 log s.
"""
import argparse
import json
import math
import os
from pathlib import Path

import numpy as np
import torch
import yaml

from eval.scores import best_of_n, effective_rank, energy_score, normalized_nll, target_scale

REFS = {  # reference ("judge") models; BTC_REF picks one. The 1.7B model is a robustness check (PREREG Amendment 6)
    "qwen35_4b": ("Qwen/Qwen3.5-4B-Base", "1001bb4d826a52d1f399e183466143f4da7b741b", ""),
    "qwen3_1_7b": ("Qwen/Qwen3-1.7B-Base", "ea980cb0a6c2ae4b936e82123acc929f1cec04c1", "_q17"),
}
EXTRA_REFS = {  # cross-family check (PREREG Amendment 14); kept out of REFS, which other scripts read as a pair
    "granite33_2b": ("ibm-granite/granite-3.3-2b-base", "c15dc681f4b2aeb4e576cdaae5434edfc17ed14d", "_g2b"),
}
QWEN, QWEN_REV, SUFFIX = {**REFS, **EXTRA_REFS}[os.environ.get("BTC_REF", "qwen35_4b")]
N_DOCS, BLOCK, K, STRIDE, N_SAMPLES = 3000, 1024, 4, 4, 16
TEST_JSONL = "~/btc-data/bin/fineweb-edu/test.jsonl"


def windows(n_docs=N_DOCS, block=BLOCK):
    """[(doc_id, gpt2_tokens, byte_offsets, text)], byte_offsets[i] = start byte of token i, plus the end."""
    os.environ.setdefault("TIKTOKEN_CACHE_DIR", os.path.expanduser("~/btc-data/tiktoken"))
    import tiktoken
    enc = tiktoken.get_encoding("gpt2")
    out = []
    with open(Path(TEST_JSONL).expanduser()) as f:
        for line in f:
            if len(out) == n_docs:
                break
            d = json.loads(line)
            toks = enc.encode_ordinary(d["text"])[:block]
            lens = [len(enc.decode_single_token_bytes(t)) for t in toks]
            off = np.concatenate([[0], np.cumsum(lens)])
            raw = b"".join(enc.decode_single_token_bytes(t) for t in toks)
            while toks:  # cut at a clean UTF-8 boundary so Qwen sees exactly the same bytes
                try:
                    text = raw[: off[len(toks)]].decode("utf-8")
                    break
                except UnicodeDecodeError:
                    toks = toks[:-1]
            if len(toks) > K + 1:
                out.append((d["id"], toks, off[: len(toks) + 1], text))
    return out


def positions(n_tok):
    return np.arange(0, n_tok - K, STRIDE)  # span t+1 .. t+K must fit inside the window


# ---------- step 1: Qwen entropies ----------

@torch.no_grad()
def cache_qwen(out):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(QWEN, revision=QWEN_REV)
    model = AutoModelForCausalLM.from_pretrained(QWEN, revision=QWEN_REV, dtype=torch.bfloat16).cuda().eval()
    res = {}
    for doc_id, _, _, text in windows(int(os.environ.get("BTC_NDOCS", N_DOCS))):
        enc = tok(text, return_offsets_mapping=True, add_special_tokens=False)
        ids = torch.tensor([enc["input_ids"]], device="cuda")
        logp = torch.log_softmax(model(ids).logits[0].float(), -1)
        ent = -(logp.exp() * logp).sum(-1)  # entropy at position j predicts token j + 1
        # char offsets -> byte offsets
        cb = np.concatenate([[0], np.cumsum([len(c.encode("utf-8")) for c in text])])
        start = cb[[a for a, _ in enc["offset_mapping"]]]
        end = cb[[b for _, b in enc["offset_mapping"]]]
        tok_ent = np.concatenate([[np.nan], ent[:-1].cpu().numpy()])  # entropy of predicting token j
        res[str(doc_id)] = np.stack([start, end, tok_ent]).astype(np.float64)
    np.savez_compressed(out / f"qwen_entropy{SUFFIX}.npz", **res)
    (out / f"qwen_meta{SUFFIX}.json").write_text(json.dumps({"model": QWEN, "revision": QWEN_REV, "docs": len(res)}))
    print(f"{QWEN} entropies for {len(res)} documents -> {out / f'qwen_entropy{SUFFIX}.npz'}")


def reference(out):
    """Per document: (kept mask, span entropy, next-token entropy) at positions(); same for every run."""
    q = np.load(out / f"qwen_entropy{SUFFIX}.npz")
    ref, n_all = {}, 0
    for doc_id, toks, off, _ in windows(int(os.environ.get("BTC_NDOCS", N_DOCS))):
        start, end, ent = q[str(doc_id)]
        bounds = set(start.astype(int)) | set(end.astype(int))
        ts = positions(len(toks))
        s, e = off[ts + 1], off[ts + K + 1]
        keep = np.array([a in bounds and b in bounds for a, b in zip(s, e)])
        span = np.array([np.nansum(ent[(start >= a) & (end <= b)]) for a, b in zip(s, e)])
        first = {int(a): v for a, v in zip(start, ent)}
        nxt = np.array([first.get(int(a), np.nan) for a in s])
        keep &= np.isfinite(nxt)  # the span must start at a Qwen token that has an entropy
        ref[doc_id] = (keep, span, nxt)
        n_all += len(ts)
    return ref, n_all


# ---------- step 2: per-run latent scores ----------

@torch.no_grad()
def run_latent(run, out):
    from model.ema import EMATarget
    from model.gpt import GPT, config_for
    from model.heads import build_head
    c = yaml.safe_load((run / "config.yaml").read_text())
    s = torch.load(run / "ckpt.pt", map_location="cpu", weights_only=True)
    net = GPT(config_for(c["size"], c["vocab_size"], c["block_size"]))
    net.load_state_dict(s["net"])
    ema = EMATarget(net)
    ema.load_state_dict(s["ema"])
    head = build_head(c["arm"], net.config.d_model, K=c["K"], hidden=c.get("head_hidden"),
                      flow_ctx=c.get("flow_ctx", 256), flow_hidden=c.get("flow_hidden", 512),
                      euler_steps=c.get("euler_steps", 16))
    assert head is not None, "A0 and A0s have no latent head"
    head.load_state_dict(s["head"])
    dev = os.environ.get("BTC_DEVICE", "cuda")  # "cpu" only for quick tests
    net, ema, head = net.to(dev).eval(), ema.to(dev), head.to(dev).eval()
    torch.manual_seed(0)
    rows, zs = {}, []
    for doc_id, toks, _, _ in windows(int(os.environ.get("BTC_NDOCS", N_DOCS))):
        x = torch.tensor([toks], device=dev)
        ts = torch.from_numpy(positions(len(toks))).to(dev)
        with torch.autocast(dev if dev == "cuda" else "cpu", dtype=torch.bfloat16):
            h = net(x)[0, ts]
        z = ema.span_only(x, ts, K)[0].float()
        samples = head.sample(h, N_SAMPLES).float()
        r = {"energy": energy_score(samples, z), "best16": best_of_n(samples, z) if samples.size(0) > 1 else None}
        if hasattr(head, "nll"):
            r["nll"] = head.nll(h.float(), z)
        if samples.size(0) > 1:  # sample spread: mean pairwise distance, i != j (does it grow with ambiguity?)
            pts = samples.transpose(0, 1)                                   # (P, n, D)
            n = pts.size(1)
            r["spread"] = torch.cdist(pts, pts).sum((1, 2)) / (n * (n - 1))
        if hasattr(head, "params") and c["arm"] == "A3":  # mixture-weight entropy per position, nats
            logpi = head.params(h.float())[0]
            r["mixH"] = -(logpi.exp() * logpi).sum(-1)
        rows[doc_id] = {k: v.cpu().numpy() for k, v in r.items() if v is not None}
        zs.append(z.cpu())
    z_all = torch.cat(zs)
    sc = float(target_scale(z_all))
    meta = {"run": str(run), "arm": c["arm"], "K": c["K"], "size": c["size"], "seed": c["seed"], "lam": c["lam"],
            "step": s["step"], "s": sc, "target_rank": float(effective_rank(z_all))}
    np.savez_compressed(out / f"latent_{run.name}.npz", meta=json.dumps(meta),
                        **{f"{d}:{k}": v for d, r in rows.items() for k, v in r.items()})
    print(json.dumps(meta))


# ---------- step 3: deciles ----------

def table(runs, out, fname="entropy_table"):
    ref, n_all = reference(out)
    span = np.concatenate([ref[d][1][ref[d][0]] for d in ref])
    nxt = np.concatenate([ref[d][2][ref[d][0]] for d in ref])
    print(f"positions kept by the alignment rule: {len(span):,} of {n_all:,} ({len(span) / n_all:.1%})")
    result = {"kept": len(span), "all": n_all, "runs": []}
    for name, var in (("span_entropy", span), ("next_token_entropy", nxt)):
        edges = np.quantile(var, np.linspace(0, 1, 11))
        dec = np.clip(np.searchsorted(edges, var, side="right") - 1, 0, 9)
        print(f"\n{name} deciles, edges (nats): {np.round(edges, 2).tolist()}")
        for run in runs:
            f = np.load(out / f"latent_{Path(run).name}.npz")
            meta = json.loads(str(f["meta"]))
            scores = {}
            for key in ("energy", "best16", "nll", "spread", "mixH"):
                if f"{next(iter(ref))}:{key}" in f.files:
                    v = np.concatenate([f[f"{d}:{key}"][ref[d][0]] for d in ref])
                    v = normalized_nll(v, meta["s"]) if key == "nll" else v if key == "mixH" else v / meta["s"]
                    scores[key] = [float(v[dec == i].mean()) for i in range(10)]
            label = f"{meta['arm']}{'K' + str(meta['K']) if meta['arm'] == 'A3' else ''} seed {meta['seed']}"
            print(f"  {label:14s} s={meta['s']:.3f} rank={meta['target_rank']:.1f}  energy/s by decile: "
                  f"{[round(x, 3) for x in scores['energy']]}")
            result["runs"].append({**meta, "bucket": name, "edges": edges.tolist(), **scores})
    (out / f"{fname}{SUFFIX}.json").write_text(json.dumps(result, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["qwen", "latent", "table"])
    ap.add_argument("runs", nargs="*")
    ap.add_argument("--out", default="~/btc-data/entropy")
    ap.add_argument("--name", default="entropy_table")  # M runs use entropy_table_M so the S table is kept
    a = ap.parse_args()
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    if a.cmd == "qwen":
        cache_qwen(out)
    elif a.cmd == "latent":
        for r in a.runs:
            run_latent(Path(r), out)
    else:
        table(a.runs, out, a.name)


if __name__ == "__main__":
    main()
