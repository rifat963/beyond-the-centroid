"""Mixture vs Gaussian NLL on text (PREREG Amendment 12). CPU only, reads the stored latent_*.npz files.
Run in Ubuntu from the project root:  python -m scripts.nll_gap --out ~/btc-data/entropy
Writes nll_gap.json next to the decile tables."""
import glob
import json
import sys
from pathlib import Path

import numpy as np

import eval.entropy_buckets as eb
from eval.scores import normalized_nll
from scripts.run_s_grid import diverged

out = Path(sys.argv[sys.argv.index("--out") + 1]).expanduser()
ref, _ = eb.reference(out)
docs = list(ref)
span = np.concatenate([ref[d][1][ref[d][0]] for d in docs])
edges = np.quantile(span, np.linspace(0, 1, 11))
dec = np.clip(np.searchsorted(edges, span, side="right") - 1, 0, 9)
doc_of = np.concatenate([np.full(int(ref[d][0].sum()), i) for i, d in enumerate(docs)])


def nll(run):
    f = np.load(out / f"latent_{run.name}.npz")
    s = json.loads(str(f["meta"]))["s"]
    return normalized_nll(np.concatenate([f[f"{d}:nll"][ref[d][0]] for d in docs]), s)


def run_of(arm, seed):
    d = [Path(p) for p in glob.glob(f"runs/sgrid_S_{arm}_*_{seed}_*") if Path(p, "DONE").exists()]
    assert len(d) == 1, (arm, seed, d)
    return d[0]


def stats(gap):
    """(a) mean gap, (b) D10 gap - D1 gap; per-document sums so the bootstrap resamples documents."""
    n = len(docs)
    S = np.zeros((n, 10)); C = np.zeros((n, 10))
    np.add.at(S, (doc_of, dec), gap); np.add.at(C, (doc_of, dec), 1)
    def f(w):  # w: document weights (counts in the resample)
        s, c = (S * w[:, None]).sum(0), (C * w[:, None]).sum(0)
        return s.sum() / c.sum(), s[9] / c[9] - s[0] / c[0], s / c
    a, b, per = f(np.ones(n))
    rng = np.random.default_rng(0)
    boot = np.array([f(np.bincount(rng.integers(0, n, n), minlength=n).astype(float))[:2] for _ in range(2000)])
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    return {"mean_gap": a, "mean_gap_ci": [lo[0], hi[0]], "d10_minus_d1": b, "d10_minus_d1_ci": [lo[1], hi[1]],
            "gap_by_decile": per.tolist()}


res = {"edges": edges.tolist(), "positions": int(len(span)), "pairs": [], "runs": {}}
for seed in (1, 2, 3):
    r3, r2 = run_of("A3K8", seed), run_of("A2", seed)
    n3 = nll(r3)
    res["runs"][f"A3K8_{seed}"] = [float(n3[dec == i].mean()) for i in range(10)]
    if diverged(r2):
        print(f"seed {seed}: A2 diverged, A3K8 reported alone, mean NLL {n3.mean():.3f}")
        continue
    n2 = nll(r2)
    res["runs"][f"A2_{seed}"] = [float(n2[dec == i].mean()) for i in range(10)]
    st = stats(n2 - n3)
    res["pairs"].append({"seed": seed, **st})
    print(f"seed {seed}: mean NLL A2 {n2.mean():.3f} A3 {n3.mean():.3f} | gap {st['mean_gap']:.3f} "
          f"{np.round(st['mean_gap_ci'], 3).tolist()} | D10-D1 {st['d10_minus_d1']:.3f} "
          f"{np.round(st['d10_minus_d1_ci'], 3).tolist()}\n  gap by decile {np.round(st['gap_by_decile'], 3).tolist()}")
(out / "nll_gap.json").write_text(json.dumps(res, indent=1))
