"""Two result figures drawn with seaborn from the recorded results (vector PDF, no new computation on models).

fig_lm_cost.pdf : test next-token loss of each latent head minus the SIGReg baseline A0s, paired by seed
                  (paper/results.json: h3 = 20M registered pairs, h3_m = 50M mixture), with the +-0.02-nat region
                  fixed in advance as negligible.
fig_targets.pdf : (a) normalized NLL of the mixture minus the Gaussian head per span-entropy decile
                  (data/nll_gap.json, PREREG Amendment 12); (b) clustering gap of the text targets against Gaussian
                  sets of the same mean and covariance in deciles 1, 5, 10 (data/target_modes.json, Amendment 13).
Run from the project root: python paper/figures/make_seaborn_figures.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
RES = json.loads((ROOT / "paper/results.json").read_text())
NLL = json.loads((OUT / "data/nll_gap.json").read_text())
TM = json.loads((OUT / "data/target_modes.json").read_text())

# same colours as the paper's other figures (Okabe-Ito; cA1-cA4 in the TeX source)
COL = {"A1": "#7F7F7F", "A2": "#E69F00", "A3": "#0072B2", "A4": "#009E73"}
sns.set_theme(style="ticks", rc={
    "font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True,
    "font.size": 8.5, "axes.labelsize": 8.5, "axes.titlesize": 8.5, "legend.fontsize": 7.5,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "axes.linewidth": 0.6, "lines.linewidth": 1.3,
    "axes.grid": True, "grid.color": "#E5E5E5", "grid.linewidth": 0.5, "axes.axisbelow": True,
    "legend.frameon": False, "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02})
WIDTH = 5.4  # inches, the Neurocomputing text width; included at \textwidth


def t_ci(x):
    x = np.asarray(x, float)
    return x.mean(), stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))


# ---------------------------------------------------------------- language-model cost (forest plot)
rows = [("A1 MSE", "A1", RES["h3"]["A1"]), ("A2 Gaussian", "A2", RES["h3"]["A2"]),
        ("A3 mixture", "A3", RES["h3"]["A3K8"]), ("A4 flow", "A4", RES["h3"]["A4"]),
        ("A3 mixture, 50M", "A3", {"diffs": list(RES["h3_m"]["per_seed"].values()),
                                   "diff": RES["h3_m"]["diff"], "ci": RES["h3_m"]["ci"]})]
seeds = pd.DataFrame([(lab, d) for lab, _, r in rows for d in r["diffs"]], columns=["head", "diff"])
fig, ax = plt.subplots(figsize=(WIDTH, 2.1))
ax.axvspan(-0.02, 0.02, color="#E8E8E8", lw=0, zorder=0)
ax.axvline(0, color="0.35", lw=0.7, zorder=1)
sns.stripplot(data=seeds, x="diff", y="head", order=[r[0] for r in rows], color="0.55", size=3.2, jitter=0.12,
              alpha=0.8, ax=ax, zorder=2)
for i, (lab, arm, r) in enumerate(rows):
    m, h = t_ci(r["diffs"])
    assert abs(m - r["diff"]) < 1e-9 and abs(h - r["ci"]) < 1e-9, lab  # same numbers as the paper's tables
    ax.errorbar(m, i, xerr=h, fmt="o", color=COL[arm], ms=5, capsize=2.5, elinewidth=1.4, zorder=3)
ax.axhline(3.5, color="0.6", lw=0.6, ls=":")
ax.text(0.0195, -0.75, "negligible ($\\pm$0.02 nats)", ha="right", va="center", fontsize=7, color="0.35")
ax.set(xlabel="test next-token loss minus A0s (nats)", ylabel="", xlim=(-0.05, 0.09))
ax.grid(axis="y", visible=False)
sns.despine(ax=ax)
fig.savefig(OUT / "fig_lm_cost.pdf")
plt.close(fig)

# ---------------------------------------------------------------- text targets: NLL advantage and clustering
fig, (a, b) = plt.subplots(1, 2, figsize=(WIDTH, 2.25), gridspec_kw={"width_ratios": [1.25, 1]})
nll = pd.DataFrame([(p["seed"], d + 1, g) for p in NLL["pairs"] for d, g in enumerate(p["gap_by_decile"])],
                   columns=["pair", "decile", "gap"])
nll["pair"] = "seed " + nll["pair"].astype(str)
sns.lineplot(data=nll, x="decile", y="gap", style="pair", markers=["o", "s"], dashes=False, color=COL["A3"],
             markersize=4, ax=a)
a.set(xlabel="span-entropy decile", ylabel="NLL(Gaussian) $-$ NLL(mixture), nats",
      xticks=range(1, 11), ylim=(0, 10), title="(a) likelihood advantage of the mixture")
a.legend(title=None, loc="lower left")

tm = pd.DataFrame([(f"seed {i + 1}", int(dec), v[0], v[1][0], v[1][1])
                   for i, run in enumerate(sorted(TM["runs"])) for dec, v in TM["runs"][run]["gap_distinct"].items()],
                  columns=["encoder", "decile", "gap", "lo", "hi"])
b.axhspan(-0.011, -0.001, color="#E8E8E8", lw=0)  # bias-corrected gap on Gaussian data (calibration, PREREG Am. 13)
b.axhline(0, color="0.35", lw=0.7)
pos = {1: 0, 5: 1, 10: 2}
for j, (enc, g) in enumerate(tm.groupby("encoder")):
    x = g["decile"].map(pos) + (j - 1) * 0.18
    b.errorbar(x, g["gap"], yerr=[g["gap"] - g["lo"], g["hi"] - g["gap"]], fmt=["o", "s", "^"][j], ms=3.8,
               color=COL["A3"], capsize=2, elinewidth=1, label=enc)
b.set(xticks=[0, 1, 2], xticklabels=["1", "5", "10"], xlim=(-0.5, 2.5), ylim=(-0.02, 0.11),
      xlabel="span-entropy decile", ylabel="clustering gap vs. Gaussian", title="(b) cluster structure of targets")
b.text(2.45, -0.006, "Gaussian data", ha="right", va="center", fontsize=6.5, color="0.35")
b.legend(loc="upper right", handletextpad=0.2)
sns.despine(fig)
fig.tight_layout(w_pad=1.5)
fig.savefig(OUT / "fig_targets.pdf")
plt.close(fig)
print("wrote fig_lm_cost.pdf, fig_targets.pdf")
