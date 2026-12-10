"""Human ambiguity norms (CLAUDE.md section 7). Run inside Ubuntu from the project root:

  python -m eval.human_norms provo  runs/<run> [runs/<run> ...]     # latent energy score vs human entropy, per arm
  python -m eval.human_norms peelle                                  # reference model (Qwen) entropy vs human entropy

Provo (osf.io/sjefs, CC-BY 4.0): for every word position in the 55 paragraphs, human entropy = -sum p log p (nats) over the
cloze responses (Response_Proportion). The model sees [EOT] + the paragraph's words before that word, and its latent head
predicts the next k = 4 GPT-2 tokens (which start with that word). Positions with fewer than 4 following tokens are skipped.
Scores are divided by the run's target scale s, computed on these Provo targets. Reported per arm: Spearman correlation
between human entropy and normalized energy score, and mean score by human-entropy quintile, with 95% bootstrap CIs over the
55 paragraphs (2,000 resamples). Caveat for the paper: the human entropy is for one word, the target spans 4 tokens.
"""
import argparse
import csv
import json
import math
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

PROVO = "~/btc-data/raw/osf/provo/Provo_Corpus-Predictability_Norms.csv"
K, EOT, N_SAMPLES, N_BOOT = 4, 50256, 16, 2000


def provo_items():
    """[(text_id, word_number, context_words, rest_words, human_entropy)] sorted by text and word."""
    groups, texts = defaultdict(list), {}
    with open(Path(PROVO).expanduser(), newline="", encoding="utf-8", errors="replace") as f:
        for r in csv.DictReader(f):
            if not r["Text_ID"] or not r["Word_Number"]:
                continue
            key = (int(r["Text_ID"]), int(r["Word_Number"]))
            texts[key[0]] = r["Text"]
            groups[key].append(float(r["Response_Proportion"]))
    items = []
    for (tid, wn), props in sorted(groups.items()):
        p = np.array(props)
        p = p / p.sum()
        words = texts[tid].split()
        items.append((tid, wn, words[: wn - 1], words[wn - 1 :], float(-(p * np.log(p)).sum())))
    return items


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


@torch.no_grad()
def provo(runs):
    os.environ.setdefault("TIKTOKEN_CACHE_DIR", os.path.expanduser("~/btc-data/tiktoken"))
    import tiktoken
    import yaml
    from eval.scores import energy_score, target_scale
    from model.ema import EMATarget
    from model.gpt import GPT, config_for
    from model.heads import build_head
    enc = tiktoken.get_encoding("gpt2")
    items = provo_items()
    print(f"Provo: {len(items):,} word positions in {len({i[0] for i in items})} paragraphs")
    out = []
    for run in map(Path, runs):
        c = yaml.safe_load((run / "config.yaml").read_text())
        s = torch.load(run / "ckpt.pt", map_location="cpu", weights_only=True)
        net = GPT(config_for(c["size"], c["vocab_size"], c["block_size"])); net.load_state_dict(s["net"])
        ema = EMATarget(net); ema.load_state_dict(s["ema"])
        head = build_head(c["arm"], net.config.d_model, K=c["K"], hidden=c.get("head_hidden"),
                          flow_ctx=c.get("flow_ctx", 256), flow_hidden=c.get("flow_hidden", 512),
                          euler_steps=c.get("euler_steps", 16))
        head.load_state_dict(s["head"])
        net, ema, head = net.cuda().eval(), ema.cuda(), head.cuda().eval()
        torch.manual_seed(0)
        paras, ents, scores, zs = [], [], [], []
        for tid, wn, ctx, rest, h_ent in items:
            a = [EOT] + (enc.encode_ordinary(" ".join(ctx)) if ctx else [])
            b = enc.encode_ordinary((" " if ctx else "") + " ".join(rest))
            if len(b) < K:
                continue
            x = torch.tensor([(a + b)[-c["block_size"]:]], device="cuda")
            t = torch.tensor([x.size(1) - len(b) - 1], device="cuda")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                h = net(x)[0, t]
            z = ema.span_only(x, t, K)[0].float()
            scores.append(float(energy_score(head.sample(h, N_SAMPLES).float(), z)[0]))
            zs.append(z.cpu()); paras.append(tid); ents.append(h_ent)
        sc = float(target_scale(torch.cat(zs)))
        e, v, paras = np.array(ents), np.array(scores) / sc, np.array(paras)
        q = np.quantile(e, [0.2, 0.4, 0.6, 0.8])
        bins = np.searchsorted(q, e)
        ids = np.unique(paras)
        rng = np.random.default_rng(0)
        boot_r, boot_m = [], []
        for _ in range(N_BOOT):
            pick = np.concatenate([np.flatnonzero(paras == p) for p in rng.choice(ids, len(ids))])
            boot_r.append(spearman(e[pick], v[pick]))
            boot_m.append([v[pick][bins[pick] == i].mean() for i in range(5)])
        boot_m = np.array(boot_m)
        r = {"run": str(run), "arm": c["arm"], "K": c["K"], "seed": c["seed"], "s": sc, "n": len(v),
             "spearman": spearman(e, v), "spearman_ci": np.percentile(boot_r, [2.5, 97.5]).tolist(),
             "quintile_edges": q.tolist(), "quintile_mean": [float(v[bins == i].mean()) for i in range(5)],
             "quintile_ci": np.percentile(boot_m, [2.5, 97.5], axis=0).T.tolist()}
        print(json.dumps({k: (round(x, 3) if isinstance(x, float) else x) for k, x in r.items() if "quintile" not in k}))
        out.append(r)
        with open(run / "eval.jsonl", "a") as f:
            f.write(json.dumps({"event": "provo", **r}) + "\n")
    return out


PEELLE = "~/btc-data/raw/osf/peelle/results/outputShort.tsv"


@torch.no_grad()
def peelle(out=None):  # default ~/btc-data/entropy/peelle{SUFFIX}.json (SUFFIX from BTC_REF)
    """Peelle et al. 2020 (osf.io/jnhqb, CC-BY 4.0): 3,085 sentences, human entropy of the final word (Response_Entropy,
    in bits, from >= 100 responses each). Reference model = Qwen (eval/entropy_buckets.py), entropy in nats of its next-token
    distribution after the sentence frame (text before the blank, no trailing space). Reports Spearman rho with a 95%
    bootstrap CI over sentences (2,000 resamples). Spearman does not depend on the entropy unit."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from eval.entropy_buckets import QWEN, QWEN_REV, SUFFIX
    out = out or f"~/btc-data/entropy/peelle{SUFFIX}.json"
    rows = list(csv.DictReader(open(Path(PEELLE).expanduser(), encoding="utf-8"), delimiter="\t"))
    tok = AutoTokenizer.from_pretrained(QWEN, revision=QWEN_REV)
    model = AutoModelForCausalLM.from_pretrained(QWEN, revision=QWEN_REV, dtype=torch.bfloat16).cuda().eval()
    human, ref = [], []
    for r in rows:
        frame = r["Question"].split("_")[0].rstrip()
        ids = torch.tensor([tok(frame, add_special_tokens=False)["input_ids"]], device="cuda")
        logp = torch.log_softmax(model(ids).logits[0, -1].float(), -1)
        ref.append(float(-(logp.exp() * logp).sum()))
        human.append(float(r["Response_Entropy"]))
    h, q = np.array(human), np.array(ref)
    rng = np.random.default_rng(0)
    boot = [spearman(h[i], q[i]) for i in (rng.integers(0, len(h), len(h)) for _ in range(N_BOOT))]
    res = {"sentences": len(h), "spearman": spearman(h, q), "spearman_ci": np.percentile(boot, [2.5, 97.5]).tolist(),
           "model": QWEN, "revision": QWEN_REV}
    print(json.dumps(res))
    Path(out).expanduser().parent.mkdir(parents=True, exist_ok=True)
    Path(out).expanduser().write_text(json.dumps(res, indent=1))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("which", choices=["provo", "peelle"])
    ap.add_argument("runs", nargs="*")
    a = ap.parse_args()
    provo(a.runs) if a.which == "provo" else peelle()


if __name__ == "__main__":
    main()
