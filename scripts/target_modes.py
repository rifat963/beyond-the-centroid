"""Target-mode check (PREREG Amendment 13): do the text targets have separate modes at ambiguous positions?
For sampled test positions in span-entropy deciles 1, 5 and 10 (4B judge), draw 64 continuations from the reference
model, embed their first 4 GPT-2 tokens with a trained EMA target encoder (span_only, same as training), and compare
their k-means (k = 8) cluster structure with a Gaussian of the same mean and covariance.
Run in Ubuntu from the project root:
  python -m scripts.target_modes sample --out ~/btc-data/entropy [--n 200]   # GPU, reference model
  python -m scripts.target_modes score  --out ~/btc-data/entropy              # GPU (small), sklearn
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

import eval.entropy_buckets as eb

DECILES, N_SAMPLES, NEW_TOKENS, KCL, N_REF, MIN_N = (0, 4, 9), 64, 10, 8, 10, 32
RUNS = ["runs/sgrid_S_A3K8_0.1_1_20261129-134508", "runs/sgrid_S_A3K8_0.1_2_20261129-183559",
        "runs/sgrid_S_A3K8_0.1_3_20261130-073044"]


def pick(out, n):
    """n random kept positions per chosen decile: [(doc index, position index, decile)]."""
    ref, _ = eb.reference(out)
    docs = list(ref)
    span = np.concatenate([ref[d][1][ref[d][0]] for d in docs])
    edges = np.quantile(span, np.linspace(0, 1, 11))
    rows = [(i, j) for i, d in enumerate(docs) for j in np.flatnonzero(ref[d][0])]
    dec = np.clip(np.searchsorted(edges, span, side="right") - 1, 0, 9)
    rng = np.random.default_rng(0)
    return [(*rows[k], q) for q in DECILES for k in rng.choice(np.flatnonzero(dec == q), n, replace=False)]


@torch.no_grad()
def sample(out, n):
    import tiktoken
    from transformers import AutoModelForCausalLM, AutoTokenizer
    enc = tiktoken.get_encoding("gpt2")
    tok = AutoTokenizer.from_pretrained(eb.QWEN, revision=eb.QWEN_REV)
    model = AutoModelForCausalLM.from_pretrained(eb.QWEN, revision=eb.QWEN_REV, dtype=torch.bfloat16).cuda().eval()
    wins = eb.windows()
    g = torch.Generator(device="cuda").manual_seed(0)
    spans, true_ok, kept, meta, t0 = [], 0, [], [], time.time()
    for n_done, (i, j, q) in enumerate(pick(out, n)):
        doc_id, toks, off, text = wins[i]
        t = int(eb.positions(len(toks))[j])
        raw = text.encode("utf-8")
        ctx = raw[: off[t + 1]].decode("utf-8")
        # sanity: re-tokenizing the true continuation alone gives the true span (checks the alignment shortcut)
        true_ok += enc.encode_ordinary(raw[off[t + 1]:].decode("utf-8", "ignore"))[:eb.K] == list(toks[t + 1:t + 1 + eb.K])
        ids = torch.tensor([tok(ctx, add_special_tokens=False)["input_ids"]], device="cuda")
        o = model(ids, use_cache=True)
        cache = o.past_key_values
        for layer in cache.layers:  # prefill once, then 64 samples share it
            if hasattr(layer, "recurrent_states"):  # linear-attention layers lack batch_repeat_interleave
                for st in (layer.conv_states, layer.recurrent_states):
                    for k_, v_ in st.items():
                        if v_ is not None:
                            st[k_] = v_.repeat_interleave(N_SAMPLES, dim=0)
            else:
                layer.batch_repeat_interleave(N_SAMPLES)
        logits, gen = o.logits[:, -1].float().repeat(N_SAMPLES, 1), []
        for _ in range(NEW_TOKENS):  # plain ancestral sampling, temperature 1: the model's own distribution
            nxt = torch.multinomial(torch.softmax(logits, -1), 1, generator=g)
            gen.append(nxt)
            o = model(nxt, past_key_values=cache, use_cache=True)
            cache, logits = o.past_key_values, o.logits[:, -1].float()
        conts = tok.batch_decode(torch.cat(gen, 1), skip_special_tokens=True)
        sp = [enc.encode_ordinary(c)[:eb.K] for c in conts]
        sp = [s for s in sp if len(s) == eb.K]  # a sample that ends within 4 GPT-2 tokens is dropped
        spans.append(np.array(sp, dtype=np.int64).reshape(-1, eb.K))
        meta.append((i, j, q, str(doc_id), t))
        if n_done % 50 == 0:
            print(f"{n_done} positions, {time.time() - t0:.0f}s, last kept {len(sp)}/{N_SAMPLES}", flush=True)
    np.savez_compressed(out / "target_modes_samples.npz", meta=np.array(meta, dtype=object),
                        **{f"s{k}": s for k, s in enumerate(spans)})
    info = {"positions": len(spans), "true_span_retokenizes": true_ok / len(spans),
            "samples_kept_mean": float(np.mean([len(s) for s in spans])), "seconds": time.time() - t0,
            "reference": eb.QWEN, "revision": eb.QWEN_REV}
    (out / "target_modes_sampling.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info))


def r2(X, rs):
    from sklearn.cluster import KMeans
    km = KMeans(KCL, n_init=10, random_state=rs).fit(X)
    return 1 - km.inertia_ / ((X - X.mean(0)) ** 2).sum()


def gauss_like(X, rng):
    """A Gaussian set with X's n, mean and sample covariance."""
    return X.mean(0) + rng.normal(0, 1 / np.sqrt(len(X) - 1), (len(X), len(X))) @ (X - X.mean(0))


def gap(X, rng):
    """k-means R^2 of X minus that of Gaussians with X's mean and covariance, with an iterated-bootstrap bias
    correction: drawing from the sample covariance adds sampling noise (null too clusterable, bias about -0.06 at
    n = 64 on Gaussian data); gap = R2(X) - 2 R2(Y) + R2(Y2), Y ~ N(X), Y2 ~ N(Y). Residual bias on Gaussian data
    -0.011 to -0.001 at n = 64, Amendment 13 note."""
    if len(X) < MIN_N:
        return np.nan
    ys = [gauss_like(X, rng) for _ in range(N_REF)]
    y = np.mean([r2(Y, 0) for Y in ys])
    y2 = np.mean([r2(gauss_like(Y, rng), 0) for Y in ys])
    return r2(X, 0) - 2 * y + y2


def boot_draws(v, docs, rng, B=2000):
    """bootstrap means over documents (positions of one document are resampled together)."""
    u = np.unique(docs)
    idx = [np.flatnonzero(docs == d) for d in u]
    return np.array([np.nanmean(v[np.concatenate([idx[k] for k in rng.integers(0, len(u), len(u))])]) for _ in range(B)])


def boot(v, docs, rng):
    """mean and 95% CI."""
    return float(np.nanmean(v)), np.percentile(boot_draws(v, docs, rng), [2.5, 97.5]).tolist()


@torch.no_grad()
def score(out):
    from model.ema import EMATarget
    from model.gpt import GPT, config_for
    import yaml
    f = np.load(out / "target_modes_samples.npz", allow_pickle=True)
    meta = f["meta"]
    spans = [f[f"s{k}"] for k in range(len(meta))]
    q = np.array([m[2] for m in meta]); docs = np.array([m[0] for m in meta])
    res = {"deciles": [int(d) + 1 for d in DECILES], "runs": {}}
    # descriptives that do not depend on the encoder
    distinct = np.array([len({tuple(s) for s in sp}) for sp in spans])
    top = np.array([max(np.unique(sp, axis=0, return_counts=True)[1]) / len(sp) for sp in spans])
    rng = np.random.default_rng(0)
    res["distinct_spans"] = {int(d) + 1: boot(distinct[q == d], docs[q == d], rng) for d in DECILES}
    res["top_span_mass"] = {int(d) + 1: boot(top[q == d], docs[q == d], rng) for d in DECILES}
    for run in RUNS:
        run = Path(run)
        c = yaml.safe_load((run / "config.yaml").read_text())
        s = torch.load(run / "ckpt.pt", map_location="cpu", weights_only=True)
        net = GPT(config_for(c["size"], c["vocab_size"], c["block_size"]))
        ema = EMATarget(net); ema.load_state_dict(s["ema"]); ema = ema.cuda()
        scale = json.loads(str(np.load(out / f"latent_{run.name}.npz")["meta"]))["s"]
        g_all, g_dis = [], []
        for sp in spans:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                X = (ema.encode_spans(torch.from_numpy(sp).cuda()).float() / scale).cpu().numpy().astype(np.float64)
            _, first = np.unique(sp, axis=0, return_index=True)
            g_all.append(gap(X, rng)); g_dis.append(gap(X[np.sort(first)], rng))
        g_all, g_dis = np.array(g_all), np.array(g_dis)
        r = {"gap_all": {}, "gap_distinct": {}, "gap_distinct_nan_frac": {}}
        for d in DECILES:
            m = q == d
            r["gap_all"][int(d) + 1] = boot(g_all[m], docs[m], rng)
            r["gap_distinct"][int(d) + 1] = boot(g_dis[m], docs[m], rng)
            r["gap_distinct_nan_frac"][int(d) + 1] = float(np.isnan(g_dis[m]).mean())
        b10 = boot_draws(g_dis[q == 9], docs[q == 9], rng); b1 = boot_draws(g_dis[q == 0], docs[q == 0], rng)
        r["gap_distinct_d10_minus_d1"] = (float(np.nanmean(g_dis[q == 9]) - np.nanmean(g_dis[q == 0])),
                                          np.percentile(b10 - b1, [2.5, 97.5]).tolist())  # deciles resampled independently
        res["runs"][run.name] = r
        print(run.name, json.dumps(r))
    print("distinct spans", res["distinct_spans"], "\ntop-span mass", res["top_span_mass"])
    (out / "target_modes.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["sample", "score"])
    ap.add_argument("--out", default="~/btc-data/entropy")
    ap.add_argument("--n", type=int, default=200)
    a = ap.parse_args()
    o = Path(a.out).expanduser()
    sample(o, a.n) if a.cmd == "sample" else score(o)
