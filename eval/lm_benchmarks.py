"""BLiMP, LAMBADA and WikiText-103 for a finished run (CLAUDE.md sections 2 and 7). Run inside Ubuntu from the project root:

  python -m eval.lm_benchmarks blimp    runs/<run>
  python -m eval.lm_benchmarks lambada  runs/<run>
  python -m eval.lm_benchmarks wikitext runs/<run>     # builds ~/btc-data/bin/wikitext103/test/00000.bin once

BLiMP: a pair counts as correct if the good sentence has the higher total log-probability (no length normalization,
the standard BLiMP rule). Every sentence starts with the end-of-text token as a BOS.
LAMBADA (EleutherAI/lambada_openai): the target is " " + the last word. Reports mean loss per target token and
accuracy (greedy prediction matches every target token). Contexts longer than block_size are cut from the left.
WikiText-103 raw test: articles joined as in the dataset, tokenized once, then eval/perplexity.py.
Results are appended to <run>/eval.jsonl.
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

from eval.perplexity import load_net, perplexity, shards

EOT = 50256


def encoder():
    os.environ.setdefault("TIKTOKEN_CACHE_DIR", os.path.expanduser("~/btc-data/tiktoken"))
    import tiktoken
    return tiktoken.get_encoding("gpt2")


@torch.no_grad()
def token_logprobs(net, seqs, block, device="cuda"):
    """seqs: list of token lists -> list of arrays of log p(token i | tokens < i), for i >= 1."""
    out = []
    for i in range(0, len(seqs), 32):
        chunk = [s[-(block + 1):] for s in seqs[i : i + 32]]
        L = max(len(s) for s in chunk)
        x = torch.full((len(chunk), L), EOT, dtype=torch.long)
        for j, s in enumerate(chunk):
            x[j, : len(s)] = torch.tensor(s)
        x = x.to(device)
        with torch.autocast(device, dtype=torch.bfloat16):
            h = net(x[:, :-1])
        logp = torch.log_softmax(net.logits(h).float(), -1).gather(-1, x[:, 1:, None])[..., 0]
        greedy = net.logits(h).argmax(-1) == x[:, 1:]
        for j, s in enumerate(chunk):
            out.append((logp[j, : len(s) - 1].cpu().numpy(), greedy[j, : len(s) - 1].cpu().numpy()))
    return out


def blimp(net, c):
    from datasets import get_dataset_config_names, load_dataset
    enc, res = encoder(), {}
    cached = Path(os.environ.get("HF_HOME", "~/.cache/huggingface")).expanduser() / "datasets" / "nyu-mll___blimp"
    # offline, get_dataset_config_names only returns ['default']; the 67 subsets are the cache folders
    names = sorted(d.name for d in cached.iterdir() if d.is_dir()) if cached.is_dir() else get_dataset_config_names("nyu-mll/blimp")
    assert len(names) == 67, f"expected 67 BLiMP subsets, found {len(names)}"
    for name in names:
        ds = load_dataset("nyu-mll/blimp", name, split="train")
        good = [[EOT] + enc.encode_ordinary(s) for s in ds["sentence_good"]]
        bad = [[EOT] + enc.encode_ordinary(s) for s in ds["sentence_bad"]]
        lg = [lp.sum() for lp, _ in token_logprobs(net, good, c["block_size"])]
        lb = [lp.sum() for lp, _ in token_logprobs(net, bad, c["block_size"])]
        res[name] = float(np.mean(np.array(lg) > np.array(lb)))
    return {"blimp_mean": float(np.mean(list(res.values()))), "blimp_subsets": len(res), "blimp": res}


def lambada(net, c):
    from datasets import load_dataset
    enc = encoder()
    ds = load_dataset("EleutherAI/lambada_openai", "default", split="test")
    seqs, n_target = [], []
    for text in ds["text"]:
        ctx, last = text.rsplit(" ", 1)
        a, b = enc.encode_ordinary(ctx), enc.encode_ordinary(" " + last)
        seqs.append([EOT] + a + b)
        n_target.append(len(b))
    losses, correct, n_tok = [], [], 0
    for (lp, gr), n in zip(token_logprobs(net, seqs, c["block_size"]), n_target):
        losses.append(-lp[-n:].sum()); n_tok += n
        correct.append(bool(gr[-n:].all()))
    return {"lambada_loss_per_token": float(np.sum(losses) / n_tok), "lambada_acc": float(np.mean(correct)),
            "lambada_items": len(correct)}


def wikitext(net, c):
    path = Path("~/btc-data/bin/wikitext103/test/00000.bin").expanduser()
    if not path.exists():
        from datasets import load_dataset
        ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="test")
        ids = encoder().encode_ordinary("".join(ds["text"]))
        path.parent.mkdir(parents=True, exist_ok=True)
        np.array(ids, dtype=np.uint16).tofile(path)
    loss, n = perplexity(net, shards(path), c["block_size"])
    return {"wikitext_loss": loss, "wikitext_perplexity": float(np.exp(loss)), "wikitext_tokens": n}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("task", choices=["blimp", "lambada", "wikitext"])
    ap.add_argument("run")
    a = ap.parse_args()
    run = Path(a.run)
    net, c, step = load_net(run, "cuda")
    r = {"event": a.task, "step": step, **{"blimp": blimp, "lambada": lambada, "wikitext": wikitext}[a.task](net, c)}
    print(json.dumps({k: v for k, v in r.items() if k != "blimp"}))
    with open(run / "eval.jsonl", "a") as f:
        f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
