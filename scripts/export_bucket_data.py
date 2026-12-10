"""Export per-position span entropies (both reference models) for the bucketing figure in the paper.
Reads the cached Qwen entropies (no GPU) through eval.entropy_buckets.reference, the same code that built the tables.
Writes paper/figures/data/bucket_data.npz. Run inside Ubuntu from the project root:
  PYTHONPATH=. python scripts/export_bucket_data.py
"""
from pathlib import Path

import numpy as np

import eval.entropy_buckets as eb

out = Path("~/btc-data/entropy").expanduser()
keeps, spans = {}, {}
for name, (model, rev, suffix) in eb.REFS.items():
    eb.QWEN, eb.QWEN_REV, eb.SUFFIX = model, rev, suffix
    ref, n_all = eb.reference(out)
    docs = sorted(ref)
    keeps[name] = np.concatenate([ref[d][0] for d in docs])
    spans[name] = np.concatenate([ref[d][1] for d in docs])
a, b = eb.REFS  # qwen35_4b, qwen3_1_7b
both = keeps[a] & keeps[b]
dest = Path("paper/figures/data")
dest.mkdir(parents=True, exist_ok=True)
np.savez_compressed(dest / "bucket_data.npz", span_4b=spans[a][keeps[a]], span_4b_both=spans[a][both],
                    span_17b_both=spans[b][both], n_all=n_all)
print("kept 4B:", int(keeps[a].sum()), "kept by both:", int(both.sum()), "of", n_all)
