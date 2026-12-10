"""Judge robustness (PREREG Amendment 6): do the ambiguity buckets depend on the reference model?
Compares span entropy from Qwen3.5-4B-Base and Qwen3-1.7B-Base at positions kept by both alignment rules:
Spearman rho, and how often a position lands in the same decile (and within one decile). Writes
~/btc-data/entropy/judge_agreement.json. Run inside Ubuntu from the project root, after both caches exist:
  PYTHONPATH=. python scripts/judge_agreement.py
"""
import json
import os
from pathlib import Path

import numpy as np

import eval.entropy_buckets as eb

out = Path(os.environ.get("BTC_ENTROPY_OUT", "~/btc-data/entropy")).expanduser()
spans, nxts, keeps = {}, {}, {}
ALL = {**eb.REFS, **eb.EXTRA_REFS}
PAIR = os.environ.get("BTC_PAIR")  # e.g. "qwen35_4b,granite33_2b" (Amendment 14); default: the two Qwen judges
REFS = {k: ALL[k] for k in PAIR.split(",")} if PAIR else eb.REFS
for name, (model, rev, suffix) in REFS.items():
    eb.QWEN, eb.QWEN_REV, eb.SUFFIX = model, rev, suffix
    ref, n_all = eb.reference(out)
    docs = sorted(ref)
    keeps[name] = np.concatenate([ref[d][0] for d in docs])
    spans[name] = np.concatenate([ref[d][1] for d in docs])
    nxts[name] = np.concatenate([ref[d][2] for d in docs])
a, b = REFS
both = keeps[a] & keeps[b]


def rank(x):
    r = np.empty(len(x)); r[np.argsort(x, kind="stable")] = np.arange(len(x)); return r


def decile(x):
    return np.clip(np.searchsorted(np.quantile(x, np.linspace(0, 1, 11)), x, side="right") - 1, 0, 9)


res = {"positions_all": int(len(both)), "kept_by_both": int(both.sum())}
for label, v in (("span_entropy", spans), ("next_token_entropy", nxts)):
    x, y = v[a][both], v[b][both]
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    dx, dy = decile(x), decile(y)
    res[label] = {"spearman": float(np.corrcoef(rank(x), rank(y))[0, 1]),
                  "same_decile": float((dx == dy).mean()), "within_one_decile": float((abs(dx - dy) <= 1).mean())}
print(json.dumps(res, indent=1))
(out / ("judge_agreement.json" if not PAIR else f"judge_agreement_{a}_{b}.json")).write_text(json.dumps(res, indent=1))
