"""Linear probes on frozen, mean-pooled final hidden states (CLAUDE.md section 7). Run inside Ubuntu from the project root:

  python -m eval.probes runs/<run>

SST-2 (train -> validation), AG News (train -> test), SNLI (train -> test, rows with label -1 dropped; input is
premise + " " + hypothesis). Train sets are capped at N_TRAIN examples, taken with a fixed seed, so every run sees the
same examples. Classifier: logistic regression (scikit-learn, L2, C chosen by 5-fold CV on the train set from a fixed
grid). Features are standardized with train statistics. Results are appended to <run>/eval.jsonl.
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

from eval.perplexity import load_net

N_TRAIN, SEED, EOT = 20000, 0, 50256
TASKS = {  # name: (dataset, config, train split, eval split, text fn)
    "sst2": ("stanfordnlp/sst2", None, "train", "validation", lambda r: r["sentence"]),
    "ag_news": ("fancyzhx/ag_news", None, "train", "test", lambda r: r["text"]),
    "snli": ("stanfordnlp/snli", None, "train", "test", lambda r: r["premise"] + " " + r["hypothesis"]),
}


@torch.no_grad()
def features(net, texts, block, batch=64):
    os.environ.setdefault("TIKTOKEN_CACHE_DIR", os.path.expanduser("~/btc-data/tiktoken"))
    import tiktoken
    enc = tiktoken.get_encoding("gpt2")
    out = []
    for i in range(0, len(texts), batch):
        seqs = [([EOT] + enc.encode_ordinary(t))[:block] for t in texts[i : i + batch]]
        L = max(map(len, seqs))
        x = torch.full((len(seqs), L), EOT, dtype=torch.long)
        mask = torch.zeros(len(seqs), L)
        for j, s in enumerate(seqs):
            x[j, : len(s)] = torch.tensor(s); mask[j, : len(s)] = 1
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h = net(x.cuda()).float()
        m = mask.cuda()[..., None]
        out.append(((h * m).sum(1) / m.sum(1)).cpu().numpy())  # mean over real tokens, causal so padding is never seen
    return np.concatenate(out)


def load(name):
    from datasets import load_dataset
    path, cfg, tr, ev, text = TASKS[name]
    split = lambda s: [r for r in load_dataset(path, cfg, split=s) if r["label"] != -1]
    train, test = split(tr), split(ev)
    rng = np.random.default_rng(SEED)
    if len(train) > N_TRAIN:
        train = [train[i] for i in sorted(rng.choice(len(train), N_TRAIN, replace=False))]
    return [text(r) for r in train], np.array([r["label"] for r in train]), [text(r) for r in test], \
        np.array([r["label"] for r in test])


def main():
    from sklearn.linear_model import LogisticRegressionCV
    from sklearn.preprocessing import StandardScaler
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    a = ap.parse_args()
    run = Path(a.run)
    net, c, step = load_net(run, "cuda")
    r = {"event": "probes", "step": step, "n_train_cap": N_TRAIN}
    for name in TASKS:
        xtr, ytr, xte, yte = load(name)
        ftr, fte = features(net, xtr, c["block_size"]), features(net, xte, c["block_size"])
        sc = StandardScaler().fit(ftr)
        clf = LogisticRegressionCV(Cs=[0.01, 0.1, 1, 10], cv=5, max_iter=2000, random_state=SEED)
        clf.fit(sc.transform(ftr), ytr)
        r[f"{name}_acc"] = float(clf.score(sc.transform(fte), yte))
        r[f"{name}_n"] = [len(ytr), len(yte)]
        print(name, r[f"{name}_acc"], flush=True)
    print(json.dumps(r))
    with open(run / "eval.jsonl", "a") as f:
        f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
