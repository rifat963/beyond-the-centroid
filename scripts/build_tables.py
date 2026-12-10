"""All paper tables from saved outputs (no new computation on models). Run inside Ubuntu from the project root:
  PYTHONPATH=. python scripts/build_tables.py
Writes paper/results_summary.md (tables) and paper/results.json (numbers for figures).
H3 uses paired test NTP differences vs A0s, a +-0.02-nat margin, and simultaneous Bonferroni intervals.
The Holm sensitivity analysis tests the equivalence margins at the one-sided .025 level.
Amendment 4 defines the stable pairs. The original cohort and all available pairs are also reported.
"""
import json
import math
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml
from scipy import stats

sys.path.insert(0, "scripts")
from run_s_grid import diverged  # Amendment 4 rule, same code that the grid used

R = Path("runs")
ENT = Path("~/btc-data/entropy").expanduser()
out, md = {}, []


def ci95(v, level=0.95):
    return stats.t.ppf(1 - (1 - level) / 2, len(v) - 1) * st.stdev(v) / len(v) ** 0.5 if len(v) > 1 else float("nan")


def name(c):
    return c["arm"] + (f"K{c['K']}" if c["arm"] == "A3" else "")


def evals(d, c):
    e = {}
    tokens_per_step = c["batch_size"] * c["grad_accum"] * c["block_size"]
    final_step = c["max_steps"] or math.ceil(c["max_tokens"] / tokens_per_step)
    test_data = Path(c["data_dir"]).expanduser() / "test"
    for line in open(d / "eval.jsonl") if (d / "eval.jsonl").exists() else []:
        r = json.loads(line)
        if r["event"] == "perplexity":
            if r["step"] == final_step and Path(r["data"]).expanduser() == test_data:
                e["test"] = r
        elif r.get("step", final_step) == final_step:
            e[r["event"]] = r
    if "test" not in e:
        raise ValueError(f"{d}: missing final-step FineWeb-Edu test evaluation")
    return e


# ---------- synthetic: H2b + E1b (b = 8) ----------
def synth(glob, label_of):
    g = defaultdict(dict)
    for d in sorted(R.glob(glob)):
        if (d / "DONE").exists():
            c = yaml.safe_load((d / "config.yaml").read_text())
            if c.get("b") == 8:
                g[label_of(c)][c["seed"]] = json.loads((d / "final.json").read_text())
    return g


h2b = synth("h2b-*", lambda c: name(c))
e1b = synth("e1b-*", lambda c: name(c) + "-matched")
syn = {}
md.append("## Synthetic, b = 8 (H2b and E1b), final step, mean +- 95% CI over seeds\n")
md.append("| head | params | n | recovery r=1/4 | r=1/8 | r=3/8 | centroid dist | energy | val NTP | per seed |")
md.append("|---|---|---|---|---|---|---|---|---|---|")
PARAMS = {"A1": "", "A2": "", "A3K64": "9.0M", "A4": "2.26M", "A3K64-matched": "2.25M", "A4-matched": "8.8M"}
for g in (h2b, e1b):
    for k, rs in sorted(g.items()):
        v = [rs[s]["recovery"] for s in sorted(rs)]
        m = lambda key: st.mean(r[key] for r in rs.values())
        syn[k] = dict(params=PARAMS.get(k, ""), n=len(v), recovery=st.mean(v), ci=ci95(v), per_seed=v,
                      r18=m("recovery_r0.125"), r38=m("recovery_r0.375"), centroid=m("centroid_distance"),
                      energy=m("energy_score"), val_ntp=m("val_ntp"))
        s = syn[k]
        md.append(f"| {k} | {s['params']} | {s['n']} | {s['recovery']:.3f} +- {s['ci']:.3f} | {s['r18']:.3f} | "
                  f"{s['r38']:.3f} | {s['centroid']:.3f} | {s['energy']:.3f} | {s['val_ntp']:.4f} | "
                  f"{[round(x, 3) for x in v]} |")
out["synthetic_b8"] = syn
a3s, a4l = syn.get("A3K64-matched", {}).get("recovery", 0), syn.get("A4-matched", {}).get("recovery", 0)
a3l, a4s = syn.get("A3K64", {}).get("recovery", 0), syn.get("A4", {}).get("recovery", 0)
if a3s >= 0.9 and a4l >= 0.9:
    v5 = "both head families recover the modes once large enough"
elif (a3s >= 0.9 and a3l >= 0.9) != (a4s >= 0.9 and a4l >= 0.9):
    v5 = "one family is more parameter-efficient"
else:
    v5 = "2 x 2 table, no ranking claim"
md.append(f"\nAmendment 5 verdict: {v5}. 2 x 2 (recovery): A3 small {a3s:.3f}, A3 large {a3l:.3f}, "
          f"A4 small {a4s:.3f}, A4 large {a4l:.3f}.\n")
out["e1b_verdict"] = v5

def text_grid(pattern):
    grid = defaultdict(dict)
    for d in sorted(R.glob(pattern)):
        if not (d / "DONE").exists():
            continue
        c = yaml.safe_load((d / "config.yaml").read_text())
        f = json.loads((d / "final.json").read_text())
        e = evals(d, c)
        arm, seed = name(c), c["seed"]
        if seed in grid[arm]:
            raise ValueError(f"{d}: duplicate run for {arm} seed {seed}")
        grid[arm][seed] = dict(run=d.name, diverged=diverged(d), val=f["val_ntp"], rank=f["hidden_rank"],
                               test=e["test"]["loss"], ev=e)
    return grid


# ---------- real text: S grid ----------
grid = text_grid("sgrid_S_*")
ARMS = ["A0", "A0s", "A1", "A2", "A3K8", "A4"]
SEEDS = sorted({s for rs in grid.values() for s in rs})
md.append(f"## Real text, S grid (seeds {SEEDS}): val and test NTP (nats)\n")
md.append("| arm | " + " | ".join(f"seed {s} test" for s in SEEDS) +
          " | mean test (non-diverged) | val mean | hidden rank | diverged |")
md.append("|---|" + "---|" * (len(SEEDS) + 4))
gt = {}
for a in ARMS:
    rs = grid[a]
    ok = [rs[s] for s in sorted(rs) if not rs[s]["diverged"]]
    cell = lambda s: (f"{rs[s]['test']:.4f}" + ("*" if rs[s]["diverged"] else "")) if s in rs else "-"
    gt[a] = dict(test=st.mean(r["test"] for r in ok), test_ci=ci95([r["test"] for r in ok]),
                 val=st.mean(r["val"] for r in ok), rank=st.mean(r["rank"] for r in ok),
                 diverged=[s for s in sorted(rs) if rs[s]["diverged"]], per_seed={s: rs[s]["test"] for s in rs},
                 runs={s: dict(run=r["run"], evaluation=r["ev"]["test"]) for s, r in rs.items()})
    md.append(f"| {a} | " + " | ".join(cell(s) for s in SEEDS) + f" | {gt[a]['test']:.4f} +- {gt[a]['test_ci']:.4f} | "
              f"{gt[a]['val']:.4f} | {gt[a]['rank']:.1f} | {gt[a]['diverged'] or 'none'} |")
md.append("\n`*` = diverged by the Amendment 4 rule (excluded from means).\n")
out["sgrid"] = gt

# H3 uses four 98.75% intervals to give at least 95% simultaneous coverage.
md.append("## H3: paired test NTP minus A0s (equivalence bound +-0.02 nats)\n")
md.append("| arm | stable pairs | mean diff | 95% CI | simultaneous CI | verdict | Holm equivalence p |")
md.append("|---|---|---|---|---|---|---|")
h3 = {}
margin, alpha = 0.02, 0.05
for a in ["A1", "A2", "A3K8", "A4"]:
    seeds = sorted(s for s in grid[a] if s in grid["A0s"])   # all paired seeds (1-3, plus 4-6 from Amendment 7)
    clean = [s for s in seeds if not grid[a][s]["diverged"] and not grid["A0s"][s]["diverged"]]
    per_seed = {s: grid[a][s]["test"] - grid["A0s"][s]["test"] for s in seeds}
    dif = [per_seed[s] for s in clean]
    initial = [per_seed[s] for s in seeds if s <= 3]
    all_pairs = list(per_seed.values())
    mean = st.mean(dif)
    se = stats.sem(dif) if len(dif) > 1 else float("nan")
    p = 1.0
    if se > 0:
        df = len(dif) - 1
        p = max(stats.t.sf((mean + margin) / se, df), stats.t.cdf((mean - margin) / se, df))
    elif se == 0:
        p = float(abs(mean) >= margin)
    h3[a] = dict(pairs=len(dif), stable_seeds=clean, diff=mean, ci=ci95(dif), diffs=dif,
                 per_seed=per_seed, initial_pairs=len(initial), initial_diff=st.mean(initial),
                 initial_ci=ci95(initial), all_pairs=len(all_pairs),
                 all_diff=st.mean(all_pairs), all_ci=ci95(all_pairs), tost_p=float(p))
m = len(h3)
adjusted = 0.0
for i, a in enumerate(sorted(h3, key=lambda a: h3[a]["tost_p"])):
    adjusted = max(adjusted, min(1.0, (m - i) * h3[a]["tost_p"]))
    h3[a]["holm_tost_p"] = adjusted
for a, r in h3.items():
    r["bonferroni_ci"] = ci95(r["diffs"], 1 - alpha / m)
    lo, hi = r["diff"] - r["bonferroni_ci"], r["diff"] + r["bonferroni_ci"]
    r["verdict"] = ("helps" if hi < -margin else "hurts" if lo > margin else
                    "no meaningful difference" if -margin < lo and hi < margin else "inconclusive")
    md.append(f"| {a} | {r['pairs']} | {r['diff']:+.4f} | +-{r['ci']:.4f} | [{lo:+.4f}, {hi:+.4f}] | "
              f"{r['verdict']} | {r['holm_tost_p']:.4f} |")
md.append("\nHolm equivalence p-values use the larger of the two one-sided p-values per head, with cutoff 0.025 "
          "to match the planned 95% interval criterion.\n")
md.append("| arm | initial pairs | initial mean and 95% CI | all pairs | all mean and 95% CI |")
md.append("|---|---|---|---|---|")
for a, r in h3.items():
    md.append(f"| {a} | {r['initial_pairs']} | {r['initial_diff']:+.4f} +- {r['initial_ci']:.4f} | "
              f"{r['all_pairs']} | {r['all_diff']:+.4f} +- {r['all_ci']:.4f} |")
out["h3"] = h3

# Secondary metrics (non-diverged runs, mean over seeds)
md.append(f"\n## Secondary metrics, S grid, mean over non-diverged seeds {SEEDS}\n")
md.append("| arm | WikiText ppl | LAMBADA acc | LAMBADA loss | BLiMP | SST-2 | AG News | SNLI | Provo rho |")
md.append("|---|---|---|---|---|---|---|---|---|")
sec = {}
for a in ARMS:
    ok = [r["ev"] for s, r in grid[a].items() if not r["diverged"]]
    g = lambda ev, k: (st.mean(e[ev][k] for e in ok if ev in e) if any(ev in e for e in ok) else float("nan"))
    sec[a] = dict(wikitext=g("wikitext", "wikitext_perplexity"), lambada_acc=g("lambada", "lambada_acc"),
                  lambada_loss=g("lambada", "lambada_loss_per_token"), blimp=g("blimp", "blimp_mean"),
                  sst2=g("probes", "sst2_acc"), ag=g("probes", "ag_news_acc"), snli=g("probes", "snli_acc"),
                  provo=g("provo", "spearman"))
    s = sec[a]
    md.append(f"| {a} | {s['wikitext']:.2f} | {s['lambada_acc']:.4f} | {s['lambada_loss']:.3f} | {s['blimp']:.4f} | "
              f"{s['sst2']:.4f} | {s['ag']:.4f} | {s['snli']:.4f} | {s['provo']:.3f} |")
out["secondary"] = sec

# ---------- real text: M grid and the descriptive noise comparison ----------
mgrid = text_grid("mgrid_M_*")
if mgrid:
    md.append("\n## M regime, 1B tokens\n")
    md.append("| arm | seeds | test NTP | WikiText ppl | LAMBADA | BLiMP | SST-2 | AG News | SNLI | rank |")
    md.append("|---|---|---|---|---|---|---|---|---|---|")
    mrows = {}
    for arm in ("A0s", "A3K8", "A1"):
        runs = mgrid[arm]
        if not runs:
            continue
        stable = [r for r in runs.values() if not r["diverged"]]
        if not stable:
            continue
        mean_metric = lambda event, key: st.mean(r["ev"][event][key] for r in stable)
        metrics = dict(test=st.mean(r["test"] for r in stable), rank=st.mean(r["rank"] for r in stable),
                       wikitext=mean_metric("wikitext", "wikitext_perplexity"),
                       lambada=mean_metric("lambada", "lambada_acc"), blimp=mean_metric("blimp", "blimp_mean"),
                       sst2=mean_metric("probes", "sst2_acc"), ag=mean_metric("probes", "ag_news_acc"),
                       snli=mean_metric("probes", "snli_acc"))
        mrows[arm] = dict(**metrics, seeds=[s for s, r in runs.items() if not r["diverged"]],
                          runs={s: dict(run=r["run"], diverged=r["diverged"], evaluation=r["ev"]["test"])
                                for s, r in runs.items()})
        md.append(f"| {arm} | {mrows[arm]['seeds']} | {metrics['test']:.4f} | {metrics['wikitext']:.2f} | "
                  f"{metrics['lambada']:.4%} | {metrics['blimp']:.4%} | {metrics['sst2']:.4%} | "
                  f"{metrics['ag']:.4%} | {metrics['snli']:.4%} | {metrics['rank']:.1f} |")
    out["mgrid"] = mrows
    pairs = {s: r["test"] - mgrid["A0s"][s]["test"] for s, r in mgrid["A3K8"].items()
             if s in mgrid["A0s"] and not r["diverged"] and not mgrid["A0s"][s]["diverged"]}
    if pairs:
        values = list(pairs.values())
        out["h3_m"] = dict(per_seed=pairs, diff=st.mean(values), ci=ci95(values))
        md.append(f"\nA3K8 vs A0s, paired test NTP: {st.mean(values):+.4f} +- {ci95(values):.4f} "
                  f"(95% CI half-width; {len(pairs)} stable pairs).")
    mdec, mnoise = ENT / "entropy_table_M_A1.json", ENT / "noise_baseline_M.json"
    if mdec.exists() and mnoise.exists():
        energy = {Path(r["run"]).name: r["energy"] for r in json.loads(mdec.read_text())["runs"]
                  if r["bucket"] == "span_entropy"}
        mix = {s: energy[r["run"]] for s, r in mgrid["A3K8"].items() if r["run"] in energy and not r["diverged"]}
        if 1 in mgrid["A1"] and 1 in mix:
            point_run = mgrid["A1"][1]["run"]
            noise = next(r["iso_mle"] for r in json.loads(mnoise.read_text())["runs"]
                         if Path(r["run"]).name == point_run)
            score = dict(point_seed1=st.mean(energy[point_run]), noise_seed1=st.mean(noise),
                         mixture_seed1=st.mean(mix[1]), mixture_mean=st.mean(map(st.mean, mix.values())),
                         mixture_seed1_wins=sum(a < b for a, b in zip(mix[1], noise)))
            out["m_noise_comparison"] = score
            md.append(f"\nMatched seed 1, normalized energy: point {score['point_seed1']:.3f}; "
                      f"calibrated noise {score['noise_seed1']:.3f}; mixture {score['mixture_seed1']:.3f}. "
                      f"Mixture mean over available seeds {score['mixture_mean']:.3f}.")

# ---------- entropy deciles ----------
for suffix, judge in (("", "Qwen3.5-4B-Base"), ("_q17", "Qwen3-1.7B-Base")):
    t = json.loads((ENT / f"entropy_table{suffix}.json").read_text())
    md.append(f"\n## Latent scores by span-entropy decile, judge {judge} (S grid, non-diverged; kept "
              f"{t['kept']:,} of {t['all']:,} positions = {t['kept'] / t['all']:.1%})\n")
    dec = defaultdict(lambda: defaultdict(list))
    for r in t["runs"]:
        if r["bucket"] != "span_entropy" or "sgrid_" not in r["run"]:
            continue
        a = ("A3K" + str(r["K"])) if r["arm"] == "A3" else r["arm"]
        if grid[a][r["seed"]]["diverged"]:
            continue
        for key in ("energy", "spread", "mixH", "nll"):
            if key in r:
                dec[a][key].append(r[key])
    res = {a: {k: np.mean(v, 0).tolist() for k, v in d.items()} for a, d in dec.items()}
    md.append("| arm | score | D1 | D2 | D3 | D4 | D5 | D6 | D7 | D8 | D9 | D10 |")
    md.append("|---|---|" + "---|" * 10)
    for a in ("A1", "A2", "A3K8", "A4"):
        for k in ("energy", "spread", "mixH"):
            if k in res.get(a, {}):
                md.append(f"| {a} | {k} | " + " | ".join(f"{x:.3f}" for x in res[a][k]) + " |")
    out[f"deciles{suffix}"] = dict(edges=[r for r in t["runs"] if r["bucket"] == "span_entropy"][0]["edges"],
                                   kept=t["kept"], all=t["all"], arms=res)

# ---------- judges and human norms ----------
for f in ("judge_agreement", "peelle", "peelle_q17"):
    out[f] = json.loads((ENT / f"{f}.json").read_text())
ja, pe, pq = out["judge_agreement"], out["peelle"], out["peelle_q17"]
md.append(f"\n## Judge robustness and human norms\n")
md.append(f"- Judge agreement (positions kept by both: {ja['kept_by_both']:,} of {ja['positions_all']:,}): span entropy "
          f"Spearman {ja['span_entropy']['spearman']:.3f}, same decile {ja['span_entropy']['same_decile']:.3f}, within one "
          f"decile {ja['span_entropy']['within_one_decile']:.3f}; next-token entropy Spearman "
          f"{ja['next_token_entropy']['spearman']:.3f}.")
md.append(f"- Peelle (3,085 sentences), model entropy vs human cloze entropy: 4B rho {pe['spearman']:.3f} "
          f"[{pe['spearman_ci'][0]:.3f}, {pe['spearman_ci'][1]:.3f}]; 1.7B rho {pq['spearman']:.3f} "
          f"[{pq['spearman_ci'][0]:.3f}, {pq['spearman_ci'][1]:.3f}].")

Path("paper").mkdir(exist_ok=True)
Path("paper/results_summary.md").write_text("# Results summary (generated by scripts/build_tables.py)\n\n" + "\n".join(md) + "\n")
Path("paper/results.json").write_text(json.dumps(out, indent=1, default=float))
print("\n".join(md))
