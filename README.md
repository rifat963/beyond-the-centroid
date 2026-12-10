# The Centroid Failure Lies in the Predictor

Code, protocol, run logs and result files for the paper

> **The Centroid Failure Lies in the Predictor: Distributional Heads for Latent Prediction in Language Models**
> Mohammad Rifat Ahmmad Rashid, Raihan Ul Islam, Mahamudul Islam, Rashedul Amin Tuhin, M. Saddam Hossain Khan,
> Aritra Das. Manuscript under review, 2026.

Joint-embedding predictive (JEPA-style) objectives add a latent loss to next-token training: a head predicts an
embedding of the upcoming text span. When the continuation is ambiguous, a squared-error head can only predict the
mean of the possible continuations (a *centroid*). This repository compares four predictor heads inside
autoregressive GPT pretraining, with the trunk, the EMA target encoder, the frozen projection and SIGReg held fixed:

| Arm | Head | Loss |
|---|---|---|
| A0 / A0s | none (A0s: SIGReg on) | next-token loss only |
| A1 | point prediction | squared error |
| A2 | diagonal Gaussian | Gaussian NLL |
| A3 | mixture density (K components) | mixture NLL |
| A4 | conditional flow matching | flow-matching loss |

It contains:

1. **A synthetic testbed with exact ground truth**: random walks on regular graphs with a controlled number of equally
   likely successors, scored by *mode recovery* and *centroid distance*.
2. **An ambiguity-bucketed evaluation on real text**: test positions of FineWeb-Edu grouped by the span entropy that a
   frozen reference model assigns them (Qwen3.5-4B-Base; checked with Qwen3-1.7B-Base, Granite-3.3-2B-Base and human
   cloze norms), with the energy score, a calibrated-noise baseline, a likelihood comparison and a target-mode check.
3. **Language-model evaluation**: held-out next-token loss (equivalence test), WikiText-103 perplexity, LAMBADA,
   BLiMP and linear probes (SST-2, AG News, SNLI).

## Repository layout

```
train.py               one entry point for all arms (config + key=value overrides; resumable)
configs/               synthetic.yaml, text_s.yaml, tinystories.yaml
model/                 gpt.py (nanoGPT-style decoder), heads.py (A1-A4), sigreg.py, ema.py (EMA target + frozen P)
data/                  synthetic_graph.py, prepare_fineweb_edu.py (URL-hash split), prepare_tinystories.py
eval/                  scores.py, synthetic_metrics.py, entropy_buckets.py, human_norms.py,
                       perplexity.py, lm_benchmarks.py, probes.py
scripts/               launchers for every experiment, analysis and table scripts (see below)
tests/smoke.py         quick checks
PREREG.md              dated protocol: hypotheses, decision rules and every amendment, in the order written
RESULTS.md             one line per finished run (config, seed, metrics, run directory)
ENV.md                 exact software and hardware versions used
runs/                  per-run config.yaml, training log (log.jsonl), evaluation log (eval.jsonl), final.json
                       (model checkpoints are not included)
results/entropy/       decile tables, noise baselines, judge agreement, human norms, NLL gap, target-mode check
paper/                 results_summary.md and results.json (all paper tables), figure data and figure script
```

Run directories are named `runs/{phase}_{size}_{arm}_{lambda}_{seed}_{date}`; `DONE` marks a finished run.
Docstrings sometimes refer to `CLAUDE.md` (the design specification) and `NOTES.md` (the dated working log); these
internal planning files are not part of the repository. The design is described in the paper and in `PREREG.md`.

## Protocol

`PREREG.md` is a dated protocol file kept with the project. Each hypothesis, decision rule and amendment was written
into it before the runs or analyses it covers, and nothing in it was deleted afterwards; amendments are dated and
state what had already been seen. It is not an entry in a public registry. Notable points that the paper reports:
the first registered synthetic test (H2) failed and was followed by a registered test with larger heads (H2b);
diverged runs are excluded by a rule fixed before the test-split results and are reported separately.

## Environment

Tested on one NVIDIA RTX 5070 Ti (16 GB) under WSL2 Ubuntu with Python 3.11, PyTorch 2.15 (CUDA 13.2) and
transformers 5.24; see `ENV.md` for every version. RTX 50-series GPUs need a PyTorch build with CUDA 12.8 or newer.

```bash
git clone https://github.com/rifat963/beyond-the-centroid.git && cd beyond-the-centroid
python -m venv ~/envs/btc && source ~/envs/btc/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu128   # or the CUDA build matching your GPU
pip install -r requirements.txt
python -m tests.smoke
```

All scripts are run from the repository root. Data, caches and model downloads go to `~/btc-data`
(`HF_HOME=~/btc-data/hf`, `TIKTOKEN_CACHE_DIR=~/btc-data/tiktoken`). `torch.compile` needs a C compiler; we used
`zig cc` through `CC=~/envs/btc/bin/zigcc` because the machine had no gcc.

## Data

| Data | Source | Use |
|---|---|---|
| Synthetic graph walks | generated by `data/synthetic_graph.py` | testbed |
| FineWeb-Edu `sample-10BT` | `HuggingFaceFW/fineweb-edu` | pretraining, val, test (URL-hash split) |
| WikiText-103, LAMBADA, BLiMP | `Salesforce/wikitext`, `EleutherAI/lambada_openai`, `nyu-mll/blimp` | evaluation |
| SST-2, AG News, SNLI | `stanfordnlp/sst2`, `fancyzhx/ag_news`, `stanfordnlp/snli` | linear probes |
| Provo cloze norms | OSF `sjefs` (CC-BY 4.0) | human ambiguity |
| Peelle et al. cloze norms | OSF `jnhqb` (CC-BY 4.0) | human ambiguity |

```bash
python -m data.prepare_fineweb_edu download --raw ~/btc-data/raw/fineweb-edu
python -m data.prepare_fineweb_edu build    --raw ~/btc-data/raw/fineweb-edu --out ~/btc-data/bin/fineweb-edu
```

The Provo and Peelle files are downloaded from OSF by hand into `~/btc-data/raw/osf/` (paths in `eval/human_norms.py`).
Reference models are loaded at fixed revisions listed in `eval/entropy_buckets.py`.

## Reproducing the experiments

Every launcher skips finished runs and resumes unfinished ones, so it can be stopped and restarted. GPU times are
for one RTX 5070 Ti.

| Experiment (paper section) | Command | Approx. time |
|---|---|---|
| Synthetic grid, 3,000 steps (H2) | `python scripts/run_grid.py` | 112 short runs |
| Synthetic b = 8, 30,000 steps (H2b) | `python scripts/run_h2b.py` | ~10 h |
| Parameter-matched heads (E1b) | `python scripts/run_e1b.py` | 25-40 min per run, 10 runs |
| Two-step continuations, long (k = 2) | `python scripts/run_k2long.py` | ~6-7 h |
| Loss-weight sweep, 20M model | `python scripts/lambda_sweep.py` | ~18 h |
| Main text grid, 20M model, seeds 1-3 | `python scripts/run_s_grid.py` | ~15 h |
| Extra seeds for the equivalence test | `python scripts/run_extra_seeds.py` | ~10 h |
| 50M model, 1B tokens | `python scripts/run_m_grid.py`, `python scripts/run_m_a1.py` | ~7 h per run |

Single runs: `python train.py --config configs/text_s.yaml arm=A3 K=8 lam=0.1 seed=1` (any yaml key can be
overridden; `--resume runs/<dir>` continues a run).

Evaluation of a finished run (examples):

```bash
python -m eval.entropy_buckets qwen   --out ~/btc-data/entropy          # reference entropies, once per reference model
python -m eval.entropy_buckets latent runs/<run> --out ~/btc-data/entropy
python -m eval.entropy_buckets table  runs/<run> [...] --out ~/btc-data/entropy
python -m eval.perplexity   runs/<run> --data ~/btc-data/bin/fineweb-edu/test
python -m eval.lm_benchmarks blimp|lambada|wikitext runs/<run>
python -m eval.probes        runs/<run>
python -m eval.human_norms   provo runs/<run> [...]    |    python -m eval.human_norms peelle
BTC_REF=qwen3_1_7b   python -m eval.entropy_buckets qwen    # second reference model (also granite33_2b)
```

Analyses reported in the paper:

| Analysis | Script | Output in `results/entropy/` |
|---|---|---|
| Calibrated-noise baseline | `python -m scripts.noise_baseline runs/sgrid_S_A1_* --out ~/btc-data/entropy` | `noise_baseline*.json` |
| Reference-model agreement | `python scripts/judge_agreement.py` (`BTC_PAIR=qwen35_4b,granite33_2b` for Granite) | `judge_agreement*.json` |
| Mixture vs Gaussian NLL | `python -m scripts.nll_gap --out ~/btc-data/entropy` | `nll_gap.json` |
| Target-mode check | `python -m scripts.target_modes sample` then `score` | `target_modes*.json` |
| Samples near true modes (synthetic) | `python -m scripts.audit_mode_coverage` | `paper/figures/data/synthetic_sample_mass.json` |
| Divergence and gradient diagnostics | `scripts/analyze_divergence.py`, `scripts/analyze_diagnostics.py` | printed |
| All paper tables | `PYTHONPATH=. python scripts/build_tables.py` | `paper/results_summary.md`, `paper/results.json` |
| Figures | `python paper/figures/make_figures.py` | `paper/figures/*.pdf` |

`scripts/build_tables.py` regenerates every table of the paper from the run logs and result files in this
repository; it needs no GPU and no model checkpoints.

## Citation

```bibtex
@unpublished{rashid2026centroid,
  title  = {The Centroid Failure Lies in the Predictor: Distributional Heads for Latent Prediction in Language Models},
  author = {Rashid, Mohammad Rifat Ahmmad and Islam, Raihan Ul and Islam, Mahamudul and Tuhin, Rashedul Amin
            and Khan, M. Saddam Hossain and Das, Aritra},
  note   = {Manuscript under review},
  year   = {2026}
}
```

## Licence

Code and result files: GNU General Public License v3.0 (see `LICENSE`). The datasets and reference models used are
subject to their own licences.
