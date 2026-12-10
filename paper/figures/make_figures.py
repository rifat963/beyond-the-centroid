"""Paper figures from the recorded results (matplotlib, vector PDF).

fig_synth.pdf   : (a) 3,000-step synthetic grid, mode recovery vs branching factor, mean and 95% CI over seeds,
                  read from RESULTS.md; (b) 30,000-step b = 8 runs, per-seed points, mean and 95% CI (results.json).
fig_deciles.pdf : (a) energy score and (b) spread relative to decile 1, by span-entropy decile (results.json).
Run from the project root: python paper/figures/make_figures.py
"""
import json
import re
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
RES = json.loads((ROOT / "paper/results.json").read_text())

# Okabe-Ito colours, same as the paper's cA1-cA4; distinct markers so the figures also read in grayscale
STYLE = {"A1": ("#7F7F7F", "s", "A1 MSE"), "A2": ("#E69F00", "^", "A2 Gaussian"),
         "A3": ("#0072B2", "o", "A3 mixture"), "A4": ("#009E73", "D", "A4 flow")}
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True,
    "font.size": 8.5, "axes.labelsize": 8.5, "axes.titlesize": 8.5, "legend.fontsize": 7.5,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "axes.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 3, "ytick.major.size": 3,
    "xtick.direction": "out", "ytick.direction": "out",
    "axes.grid": True, "grid.color": "#E5E5E5", "grid.linewidth": 0.5, "axes.axisbelow": True,
    "legend.frameon": False, "lines.linewidth": 1.3, "lines.markersize": 4,
    "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})
WIDTH = 5.4  # inches = 390pt, the Neurocomputing (elsarticle preprint) text width; figures are included at \textwidth


def ci95(x):
    """Half-width of the t-based 95% CI of the mean (the paper's convention)."""
    x = np.asarray(x, float)
    return 0.0 if len(x) < 2 else stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))


def short_grid():
    """Recovery per (head, b) from the 3,000-step grid in RESULTS.md: runs gate2-* (A1 seeds 0-2) and h2-*;
    the latest record wins when a (head, b, seed) was run more than once."""
    rec = {}
    pat = re.compile(r"^- (\S+ \S+) \| data=synthetic size=S arm=(A\d)\w* K=(\d+) b=(\d+) k=1 .*?mu=0\.01 seed=(\d+) \|"
                     r".*?recovery=([0-9.]+).*\| runs/((?:gate2|h2)-b\d+-k1_\S+)$")
    for line in (ROOT / "RESULTS.md").read_text(encoding="utf8").splitlines():
        m = pat.match(line)
        if not m:
            continue
        when, arm, K, b, seed, r, run = m.groups()
        if arm == "A3" and K != "8":
            continue  # the figure shows the K = 8 mixture
        key = (arm, int(b), int(seed))
        if key not in rec or when > rec[key][0]:
            rec[key] = (when, float(r))
    out = defaultdict(dict)
    for (arm, b, seed), (_, r) in rec.items():
        out[arm].setdefault(b, []).append(r)
    return out


def fig_synth():
    grid = short_grid()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(WIDTH, 2.35), gridspec_kw={"width_ratios": [1, 1.3], "wspace": 0.3})
    bs = [1, 2, 4, 8]
    short = {"A1": "MSE", "A2": "Gaussian", "A3": r"mixture ($K{=}8$)", "A4": "flow"}
    dodge = {"A1": -0.12, "A2": -0.04, "A3": 0.04, "A4": 0.12}  # log2 offsets so heads at 0 do not hide each other
    for arm, (c, m, lab) in STYLE.items():
        mean = [np.mean(grid[arm][b]) for b in bs]
        ci = [ci95(grid[arm][b]) for b in bs]
        lab = short[arm]
        ax1.errorbar([b * 2 ** dodge[arm] for b in bs], mean, yerr=ci, color=c, marker=m, label=lab, capsize=2, elinewidth=0.8, capthick=0.8,
                     markeredgecolor="white", markeredgewidth=0.4)
    ax1.set_xscale("log", base=2)
    ax1.set_xticks(bs, [str(b) for b in bs])
    ax1.minorticks_off()
    ax1.set_ylim(-0.04, 1.3)
    ax1.set_yticks(np.arange(0, 1.01, 0.2))
    ax1.set_xlabel(r"branching factor $b$")
    ax1.set_ylabel("mode recovery")
    ax1.set_title("(a) 3,000 steps", loc="left")
    ax1.legend(loc="upper center", ncol=2, handlelength=1.2, fontsize=7, borderaxespad=0.1, columnspacing=1.0)

    s = RES["synthetic_b8"]
    bars = [("A1", "A1", "MSE"), ("A2", "A2", "Gauss."), ("A3K64", "A3", "mixture\n9.0M"), ("A4", "A4", "flow\n2.3M"),
            ("A3K64-matched", "A3", "mixture\n2.3M"), ("A4-matched", "A4", "flow\n8.8M")]
    x = np.arange(len(bars))
    rng = np.random.default_rng(0)  # horizontal jitter of the seed dots only
    for i, (key, arm, _) in enumerate(bars):
        c = STYLE[arm][0]
        matched = "matched" in key
        ax2.bar(i, s[key]["recovery"], width=0.62, color=c, alpha=0.4 if matched else 0.85,
                edgecolor=c, linewidth=0.8)
        ax2.errorbar(i, s[key]["recovery"], yerr=s[key]["ci"], color="black", capsize=2.5, elinewidth=0.8,
                     capthick=0.8)
        ps = np.asarray(s[key]["per_seed"])
        ax2.scatter(i + rng.uniform(-0.13, 0.13, len(ps)), ps, s=7, color="black", alpha=0.55, linewidths=0,
                    zorder=3)
        ax2.text(i, s[key]["recovery"] + s[key]["ci"] + 0.03, f"{s[key]['recovery']:.2f}", ha="center",
                 va="bottom", fontsize=7)
    ax2.axvline(3.5, ymax=0.86, color="#999999", lw=0.6, ls=(0, (3, 2)))
    ax2.text(1.5, 1.14, "main runs", ha="center", fontsize=7, color="#444444")
    ax2.text(4.5, 1.14, "parameter-matched", ha="center", fontsize=7, color="#444444")
    ax2.set_xticks(x, [b[2] for b in bars], fontsize=6.8)
    ax2.tick_params(axis="x", length=0)
    ax2.grid(axis="x", visible=False)
    ax2.set_ylim(0, 1.25)
    ax2.set_yticks(np.arange(0, 1.01, 0.25))
    ax2.set_ylabel(r"mode recovery at $b=8$")
    ax2.set_title("(b) 30,000 steps, 5 seeds", loc="left")
    fig.savefig(OUT / "fig_synth.pdf")
    plt.close(fig)
    return grid


def fig_deciles():
    d = RES["deciles"]["arms"]
    dec = np.arange(1, 11)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(WIDTH, 2.3), gridspec_kw={"wspace": 0.32})
    for arm, key in [("A1", "A1"), ("A2", "A2"), ("A3", "A3K8"), ("A4", "A4")]:
        c, m, lab = STYLE[arm]
        ax1.plot(dec, d[key]["energy"], color=c, marker=m, label=lab, markeredgecolor="white", markeredgewidth=0.4)
        if "spread" in d[key]:
            sp = np.asarray(d[key]["spread"])
            ax2.plot(dec, sp / sp[0], color=c, marker=m, label=lab, markeredgecolor="white", markeredgewidth=0.4)
    for ax in (ax1, ax2):
        ax.set_xticks(dec)
        ax.set_xlabel("span-entropy decile (10 = most ambiguous)")
    ax1.set_ylabel(r"energy score / $s$")
    ax1.set_title("(a) Energy score (lower is better)", loc="left")
    ax1.legend(loc="center right", handlelength=1.6)
    ax2.set_ylabel("spread relative to decile 1")
    ax2.set_title("(b) Predictive spread", loc="left")
    ax2.legend(loc="upper left", handlelength=1.6)
    fig.savefig(OUT / "fig_deciles.pdf")
    plt.close(fig)


def decile(x):
    """Decile index 0-9 with the same rule as eval/entropy_buckets.py and scripts/judge_agreement.py."""
    return np.clip(np.searchsorted(np.quantile(x, np.linspace(0, 1, 11)), x, side="right") - 1, 0, 9)


def fig_buckets():
    """Span-entropy buckets on real text: distribution with decile edges, and agreement of the two reference models.
    Per-position data from scripts/export_bucket_data.py; checked against results.json below."""
    f = np.load(OUT / "data/bucket_data.npz")
    s4, x, y = f["span_4b"], f["span_4b_both"], f["span_17b_both"]
    edges = np.quantile(s4, np.linspace(0, 1, 11))
    assert len(s4) == RES["deciles"]["kept"] and np.allclose(edges, RES["deciles"]["edges"])
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    rho = stats.spearmanr(x, y).statistic
    dx, dy = decile(x), decile(y)
    agree = RES["judge_agreement"]["span_entropy"]
    assert abs(rho - agree["spearman"]) < 1e-3 and abs((dx == dy).mean() - agree["same_decile"]) < 1e-6

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(WIDTH, 1.95), gridspec_kw={"wspace": 0.45,
                                                                                    "width_ratios": [1.2, 1, 1.05]})
    xmax = 25.0  # shortcut: the long tail above 25 nats (max 35.4, under 1% of positions) is cut for readability
    for i in range(10):
        ax1.axvspan(edges[i], min(edges[i + 1], xmax), color="#E8E8E8" if i % 2 else "white", lw=0)
    ax1.hist(s4[s4 <= xmax], bins=100, weights=np.full((s4 <= xmax).sum(), 1e-3), color="#0072B2", alpha=0.85, lw=0)
    ymax = ax1.get_ylim()[1]
    for i, lab in ((0, "D1"), (4, "D5"), (9, "D10")):
        ax1.text((edges[i] + min(edges[i + 1], xmax)) / 2, ymax * 0.97, lab, ha="center", va="top", fontsize=6.5)
    ax1.set_xlim(0, xmax)
    ax1.set_xlabel("span entropy (nats)")
    ax1.set_ylabel("positions (thousands)")
    ax1.grid(False)
    ax1.set_title("(a) Distribution and deciles", loc="left")

    hb = ax2.hexbin(x, y, gridsize=40, extent=(0, xmax, 0, xmax), bins="log", cmap="Greys", mincnt=1, lw=0.1)
    ax2.plot([0, xmax], [0, xmax], color="#D55E00", lw=0.8, ls=(0, (3, 2)))
    ax2.text(0.04, 0.96, rf"$\rho = {rho:.2f}$", transform=ax2.transAxes, ha="left", va="top", fontsize=7.5)
    ax2.set_xlim(0, xmax)
    ax2.set_ylim(0, xmax)
    ax2.set_xlabel("Qwen3.5-4B (nats)")
    ax2.set_ylabel("Qwen3-1.7B (nats)")
    ax2.grid(False)
    ax2.set_title("(b) Two reference models", loc="left")

    m = np.zeros((10, 10))
    np.add.at(m, (dy, dx), 1)
    m /= m.sum(axis=0, keepdims=True)  # each column (4B decile) sums to 1
    im = ax3.imshow(m, origin="lower", cmap="Blues", vmin=0, vmax=1, extent=(0.5, 10.5, 0.5, 10.5),
                     aspect="auto")
    ax3.set_xticks([1, 5, 10])
    ax3.set_yticks([1, 5, 10])
    ax3.set_xlabel("decile, Qwen3.5-4B")
    ax3.set_ylabel("decile, Qwen3-1.7B")
    ax3.grid(False)
    cb = fig.colorbar(im, ax=ax3, fraction=0.046, pad=0.04)
    cb.ax.tick_params(labelsize=6.5, width=0.5, length=2)
    cb.outline.set_linewidth(0.5)
    ax3.set_title("(c) Decile agreement", loc="left")
    fig.savefig(OUT / "fig_buckets.pdf")
    plt.close(fig)
    print(f"buckets: rho {rho:.3f}, same decile {(dx == dy).mean():.3f}, within one {(abs(dx - dy) <= 1).mean():.3f}, "
          f"above {xmax:.0f} nats {(s4 > xmax).mean():.4f}")


if __name__ == "__main__":
    grid = fig_synth()
    # self-check: the short-grid means must match the values quoted in the paper text and NOTES.md
    means = {(a, b): round(float(np.mean(v)), 3) for a in grid for b, v in grid[a].items()}
    for (a, b), want in {("A3", 2): 0.831, ("A3", 4): 0.559, ("A3", 8): 0.230, ("A1", 8): 0.0, ("A2", 8): 0.0,
                         ("A4", 8): 0.0}.items():
        assert abs(means[(a, b)] - want) < 0.0015, (a, b, means[(a, b)], want)
    print("seeds per (head, b):", {f"{a} b{b}": len(v) for a in sorted(grid) for b, v in sorted(grid[a].items())})
    fig_deciles()
    fig_buckets()
    print("wrote", OUT / "fig_synth.pdf", OUT / "fig_deciles.pdf")
