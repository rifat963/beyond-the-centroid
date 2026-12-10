# PREREG — tests fixed before the results they judge (written 2026-11-26)

Written by Claude under the user's delegation. Any later change must be dated here with the reason.

## Already seen when this was written
- Gate 1 (one seed each): no evidence for or against the hypotheses.
- mu sweep, A1 only, seed 0, b = 4: mode recovery 0.000 at every mu; centroid distance 0.27 to 0.42.
- Gate 2, A1 b = 1 seed 0: recovery 0.999, centroid distance 0.79 (b = 1 has one mode, so centroid = mode).
- Not seen: any A2, A3 or A4 result on synthetic data beyond 120- and 600-step code trials; any real-text
  comparison beyond 600 steps; any value of mode_spread or nearest_mode_distance for b >= 2.

## Gate 2 (kill switch, A1 at mu = 0.01, 3 seeds, k = 1)
- **Control:** b = 1 mean recovery >= 0.9. If it fails, the test is *inconclusive*.
- **Centroid behaviour:** at b = 8, mean recovery <= 0.10 AND mean centroid distance <= 0.5 x mean mode_spread.
- **Killed** if the control passes and either condition fails. Then the fallback paper applies.
- The same test is repeated at mu = 0.001; if the verdicts differ, report both and call it mu-dependent.
- Caveat: with a converged MSE loss the optimum is the conditional mean, so this is close to
  guaranteed. Passing shows the testbed works; it is not a discovery.

## H2 (synthetic, k = 1; also k = 2 at b = 2 and 4)
- Primary: at b = 8, A3 (K = 8) and A4 each have mean mode recovery >= 0.9 x the perfect-sampler ceiling
  (N = 64) and beat A2 by >= 0.20, paired by seed, 95% CI excluding 0.
- A2 is the unimodal control. If A2 matches A3 or A4, H2 fails. K = 4 is expected to fail at b = 8 by design.
- Report the energy score for all arms as the second outcome, and recovery at radius 1/8, 1/4 and 3/8.

## H3 (real text, S and M, FineWeb-Edu, mu and lambda fixed by their rules)
- Primary outcome: test-split NTP loss, each arm minus **A0s**, paired by seed, 95% CI.
- Smallest effect that matters: 0.02 nats, an arbitrary choice made before any such run. An arm "helps" if the
  whole CI is below -0.02, "hurts" if above +0.02, "no meaningful difference" if inside +-0.02, else inconclusive.
- A1 to A4 are four comparisons: Holm correction. Secondary: BLiMP, LAMBADA, probes, WikiText perplexity.

## H4
- Descriptive: compare the effect against A0s at S, M, L. With three sizes there is no trend test.

## Seeds
- 3 seeds give a t multiplier of 4.3, so CIs are wide. S synthetic and S text should use 5 seeds (t = 2.8).
  M and L stay at 3 unless the user approves the GPU time. Never drop a seed.

## Reporting rules
- Report every arm, seed and sweep value, including failures. No change of rule after the result it judges.
- Anything not listed here is labelled exploratory.

## Amendment 1 (2026-11-26, about 02:45), before the runs it covers
- **Seen first:** the pilot at 3,000 steps, b = 8, seed 0. A2: recovery 0, loss flat. A3 (K = 8): recovery 0.223, loss still
  falling fast. A4: recovery 0, loss falling slowly. No seed 1 to 4 result, and no b = 1, 2 or 4 result for A2 to A4.
- **Problem:** PREREG did not fix the number of steps; 3,000 is too few to judge A3 and A4.
- **Convergence pilot:** A2, A3 (K = 8), A4 at b = 8, seed 0, 15,000 steps, same settings otherwise.
  An arm is **converged** if mode recovery changes by less than 0.02 between step 12,000 and step 15,000.
- **Rule:** if A3 and A4 are both converged, all arms (A1 to A4, all b, all seeds, k = 1 and 2) use 15,000 steps. If not, one
  more pilot at 30,000 steps. The rule does not depend on whether recovery reaches 0.9.
- H2 thresholds are unchanged. The finished 3,000-step runs are reported as the short-budget result, labelled as such.
- **Correction to Amendment 1 (02:40):** it was written at about 02:37, not 02:45. When it was written, three more grid runs
  had already finished but I had not looked at them: A3 (K = 4) b = 8, A2 b = 4, A3 (K = 4) b = 4, all seed 0, 3,000 steps.

## Amendment 2 — NOT ADOPTED (drafted 2026-11-26 03:40; closed 10:45)
**Status:** its own condition failed (end-to-end pilot: A3 K=64 0.741, A4 0.699, both < 0.9). The user accepted at 10:45
that H2 fails as registered. Kept here unchanged as a record of what was proposed.
- **Seen first:** the exploratory diagnosis (NOTES.md 03:40) on a frozen trunk, one seed, b = 8: A4 with a larger head recovers 0.975 to 0.986,
  A3 with K = 64 recovers 0.893, A2 0. The pilot (Amendment 1) with the planned heads: A3 0.395, A4 about 0.
- **Proposed heads for the amended grid:** A4 with ctx 512, hidden 1024, 64 Euler steps; A3 with K = 64 (the plan's K in {4, 8} stay as
  registered arms); A1 and A2 with hidden width 1024 so every arm gets a bigger head. 30,000 steps only if the end-to-end pilot needs it.
- **Not changed:** the H2 thresholds, seeds, mu, lambda and metrics.
- **End-to-end pilot before any grid:** A2 (hidden 1024), A3 (K = 64), A4 (larger), b = 8, seed 0, 15,000 steps, in a throwaway copy,
  exploratory. Adopt only if an arm reaches 0.9 x ceiling end to end; otherwise H2 fails as registered.

## H2b — follow-up test, written 2026-11-26 11:00, before any of its runs (DRAFT until the user approves the GPU time)
**What this is:** a new test written *after* H2 failed. H2 stays failed and is reported first. H2b asks a narrower question: do
larger multimodal heads, trained longer, recover the modes end to end? The paper must say it was written after seeing the results below.
- **Seen first:** the H2 grid (3,000 steps, 5 seeds; b = 8: A3 K=8 0.230, A4 0, A2 0, A1 0); the 15,000-step pilot (A3 K=8 0.395,
  A4 about 0); the fixed-target diagnosis (A3 K=64 0.893, A4 larger 0.975 to 0.986); pilotB (seed 0, b = 8, 15,000 steps: A2 0,
  A3 K=64 0.741, A4 larger 0.699, A4 still rising +0.050 from step 12,000 to 15,000). No run at 30,000 steps has been seen.
- **Heads (exactly as in pilotB, plus A1 and A3 for equal treatment):**
  - A1 and A2: MLP hidden width 1,024 (planned: d = 512).
  - A3: K = 64, MLP hidden width 1,024. (pilotB's A3 used hidden 512; widening it is for equal treatment, not tested.)
  - A4: context width 512, velocity hidden width 1,024, Euler 64 steps at evaluation (planned: 256, 512, 16).
  - These are set by new config keys whose defaults equal the planned heads, so earlier runs are unaffected.
- **Runs:** k = 1, b = 8, arms A1, A2, A3 (K = 64), A4, seeds 0 to 4, 30,000 steps, everything else as in the H2 grid
  (mu = 0.01, lambda = 0.1, same data seeds, N = 64 samples). Control: b = 1, seed 0, A3 and A4 (must reach >= 0.9, or H2b is inconclusive).
  22 runs, estimated 9 to 11 h of GPU. Evaluated at the final step only, never the best step.
- **Test, per arm (A3 K=64 and A4 judged separately):** mean recovery at r = 1/4 >= 0.9 x ceiling (0.900) AND >= A2 + 0.20, paired by
  seed, 95% t-CI (n = 5) of the difference above 0. Verdict for each arm: pass or fail. "H2b supported" if at least one arm passes; the
  paper names which. A2 >= A3 or A4 within 0.20 means that arm fails.
- **Secondary, reported for every arm:** recovery at r = 1/8 and 3/8, centroid distance, nearest-mode distance, energy score, recovery
  curve every 1,000 steps.
- **Fixed in advance:** no further amendment of H2b after any of its results; no longer run that depends on its result; b = 2 and 4,
  and k = 2, are not part of H2b (exploratory if run later). If the user stops the grid part way, report what finished as incomplete.

## Amendment 3 — lean plan (2026-11-29 10:40), written before any S grid result exists
Context: the S grid (seeds 1-3) started 10:28; no run of it had finished. The Gate 3 sweep (seed 0) showed all arms
within 0.004 nats of A0s, A4 worse. User asked for a critical, lean plan with no unnecessary runs (approved in chat).
1. **Paper question, fixed now:** does fixing the centroid (H2/H2b on synthetic; entropy-decile scores on text) carry
   over to the language model (H3)? Both outcomes are reported; a null H3 next to a working latent fix is the main
   result, not a failure.
2. **S grid arms:** A0, A0s, A1, A2, A3 K=8, A4 (A3 K=4 dropped; K=8 is the mixture arm used everywhere else on text).
   H3 comparisons: A1, A2, A3K8, A4 vs A0s, Holm over 4, rule unchanged (+-0.02 nats on test NTP, paired by seed).
3. **Seeds:** 1, 2, 3 at S (seed 0 was the lambda-selection seed; reported separately). Conditional rule fixed now:
   if any arm's H3 verdict at S is "inconclusive", add seeds 4 and 5 for A0s and that arm only. Otherwise stop at 3.
4. **M:** A0s, A1, A3K8 only, 3 seeds (9 runs), at the S lambdas. Not A0, A2, A4.
5. **L:** only if some arm's M CI excludes 0 vs A0s; then A0s and that arm, 3 seeds. Otherwise no L runs, and H4 is
   reported as "not tested at L".
6. **Dropped:** target ablation (span_only vs in_context); A3 K=4 beyond the seed-0 sweep.
7. **Headline text test of the latent fix (H2 on text), fixed now:** on the FineWeb-Edu test windows, normalized energy
   score per Qwen span-entropy decile, A3K8 vs A1, paired by seed (seeds 1-3). "Fix carries to text" if A3K8's energy
   score is lower than A1's in the top three deciles with the 95% CI of the paired difference below 0. Descriptive for
   A2 and A4.
8. **Explanation (exploratory):** gradient cosine between latent and NTP losses, and A3 mixture usage, from logs.

## Amendment 4 — late divergence rule (2026-11-29 ~19:50), before any test-split result and before seeds 2-3 finish
Seen when written: val NTP of 11 finished S grid runs (seed 1 all arms, seed 2 A0-A3) and the 22 sweep runs.
3 of 33 text runs diverged late (A4 lam 0.1 seed 0, A0 seed 1, A2 seed 2), including A0, which has no latent head;
every other run kept grad norm <= 3. Treated as a backbone-recipe instability. User chose this rule in chat.
1. **Divergence rule (arm-blind, mechanical):** a run is "diverged" if its grad norm exceeds 3 after step 100, or its
   final val NTP is more than 0.05 above its lowest logged val NTP.
2. **Replacement seeds:** each H3 arm (A1, A2, A3K8, A4) needs 3 seeds where both it and A0s are non-diverged (pairs);
   A0 needs 3 non-diverged seeds. Missing pairs are filled with seeds 4, 5, 6 in order, running only the arm and A0s
   at that seed if A0s has not run it. Cap: seed 6. If an arm still lacks 3 pairs, report it with the pairs it has.
3. **Analysis:** primary H3 test as registered, on the non-diverged pairs (3 per arm). Also reported: (a) the same test
   on seeds 1-3 including diverged runs; (b) divergence count per arm, with every diverged run listed.
   Divergence frequency is itself reported as a result (it may differ by arm, e.g. A4).
4. Amendment 3 item 3 (seeds 4-5 if inconclusive) now applies after this step, with the next unused seeds.
5. Before M: a short stability check of the recipe (A0 only) is planned; its design will be written here before it runs.

## Amendment 5 — E1b, parameter-matched heads (2026-11-29 ~20:45), before any E1b run (exploratory)
Seen when written: H2b (A3 K64 9.0M params 0.951; A4 2.3M params 0.880). Question: is A3 > A4 only head size?
Runs: A3 K=64 with head_hidden 256 (2.25M params) and A4 with flow_hidden 2560 (8.8M), b = 8, 5 seeds, otherwise
as H2b (scripts/run_e1b.py). Reported in full, both directions, whatever they show:
- If A3-small >= 0.9 and A4-large >= 0.9: "both head families recover the modes once large enough".
- If only one family reaches 0.9 at both sizes: that family is more parameter-efficient on this task.
- Otherwise: report recovery against head size as a 2 x 2 table, no ranking claim.

## Amendment 6 — judge robustness (2026-11-29 ~21:00), before any of its computation
Second reference model Qwen/Qwen3-1.7B-Base (revision ea980cb0a6c2ae4b936e82123acc929f1cec04c1, text-only; planned in
CLAUDE.md as the robustness check). On the same 3,000 test windows: (1) Spearman of span entropy between the two
judges at positions kept by both, and fraction in the same decile / within one decile (scripts/judge_agreement.py);
(2) the entropy-decile table recomputed with 1.7B deciles; (3) Peelle Spearman for 1.7B. The headline uses the 4B
judge as registered; the 1.7B results are reported next to it, whatever they show.

## Amendment 7 — extra seeds for H3 (2026-12-02 11:39), written before the first seed-4+ run was launched
Seen when written: the full S-grid H3 analysis at seeds 1-3 (all four arms "inconclusive" under Holm; NOTES
2026-12-01 05:45). This applies Amendment 3 item 3 as ordered by Amendment 4 item 4; no new rule is added.
Runs (scripts/run_extra_seeds.py, approved by the user in chat): A1, A3K8, A4 seeds 4, 5; A2 seeds 4 (replacement for
its diverged seed 2), 5, 6; A0s seeds 4, 5, 6. A0 replacement seeds are not run (A0 is outside the H3 test).
Analysis: the registered H3 test on all non-diverged pairs per arm (5 per arm if none diverge), Amendment 4 rule
unchanged; new divergences are reported and not replaced. The headline entropy-decile test (Amendment 3 item 7)
stays on seeds 1-3 as registered; seeds 4+ are reported for it only as a check.

## Amendment 8 — k = 2 check with long training (2026-12-03 04:07), before any of its runs (exploratory)
Seen when written: the planned k = 2 check at 3,000 steps (24 runs, 3 seeds; not yet in the paper): mode recovery
(r = 1/4) A1 0.000 / 0.000, A2 0.000 / 0.000, A3 K=8 0.031 / 0.001, A4 0.000 / 0.000 at b = 2 / 4. At k = 1 the same
short training gave A3 K=8 only 0.230 at b = 8, while 30,000 steps with larger heads gave 0.95-0.99, so the k = 2
null may be a training-length effect. Approved by the user in chat ("do the necessary runs").
Runs (scripts/run_k2long.py): k = 2, b in {2, 4} (4 and 16 two-step modes), 30,000 steps, mu 0.01, lam 0.1, 64 Euler
steps, seeds 0-2, with the two large heads of the main runs: A3 K=64, head_hidden 1024 (9.0M params) and A4
flow_ctx 512, flow_hidden 2560 (8.8M params). 12 runs, about 6-7 h.
Analysis: mode recovery (r = 1/4, also 1/8 and 3/8) and centroid distance, mean and 95% CI over seeds, next to the
perfect-sampler ceiling 1 - (1 - 1/M)^64 (M = 4: 1.000; M = 16: 0.984). Reported in full whatever they show, together
with the 3,000-step k = 2 check. No threshold claim is registered; K = 64 can cover the 16 modes at b = 4.

## Amendment 9 — M runs (2026-12-03 04:20), before any M-size run exists (fixes the design left open by Amendment 4 item 5)
Approved by the user in chat ("do the necessary runs", "i am going to bed do what u need to do"). Arms, seeds and
lambdas are those of Amendment 3 item 4; nothing is re-tuned at M (decided now, before any M result).
1. **Stability check (Amendment 4 item 5):** A0 (mu 0), size M, seed 1, the S text recipe (configs/text_s.yaml with
   size=M), 2,000 steps (65.5M tokens; the cosine schedule spans the 2,000 steps), phase "mcheck". Pass = no NaN or
   inf, grad norm <= 3 after step 100, final val NTP below the step-1000 val NTP. It also gives the M tokens/s and
   the grid ETA. It cannot detect late spikes (at S they came at 61-95% of training); those are handled by item 3.
   If it fails, the grid does not start and the user decides.
2. **Grid:** A0s, A1 (lam 0.1), A3 K=8 (lam 0.1); mu 3e-5; seeds 1, 2, 3, seed-major order; 1B tokens (30,518 steps
   at 32,768 tokens per step); lr 6e-4, warmup 500, everything else as at S. Phase "mgrid". 9 runs.
3. **Divergence:** Amendment 4 rule unchanged. Replacement seeds 4-6 (A0s and the arm missing a pair) follow
   Amendment 4 item 2, but each replacement batch at M needs the user's yes (about 5 h per run); until then a missing
   pair is reported as missing.
4. **Analysis:** H3 at M exactly as at S: test NTP difference vs A0s, paired by seed, +-0.02 nats, Holm over the 2
   arms (A1, A3K8). Secondary: WikiText-103 and FineWeb-Edu test perplexity, BLiMP, LAMBADA, probes, entropy-decile
   energy scores (headline test of Amendment 3 item 7, A3K8 vs A1, at M). H4 = whether the S verdicts hold at M.
   Amendment 3 item 5 (L only if an M CI excludes 0 vs A0s) is unchanged.
5. **Change (2026-12-03, 11:20), before any M grid run has finished:** the user chose to drop A1 at M to save GPU
   time (measured 40-44k tokens/s, about 6.9 h per run; 9 runs = 62 h, 6 runs = 41 h). The M grid is now A0s and
   A3 K=8 (lam 0.1), seeds 1-3, 6 runs. H3 at M is tested for A3K8 vs A0s only (one comparison, no Holm correction
   needed); the headline entropy-decile test at M (A3K8 vs A1) cannot be run and is reported as not tested at M.
   Everything else in items 1-4 is unchanged.

## Amendment 10 — calibrated-noise baseline (2026-12-07 19:40), prompted by a reviewer comment; written before it is computed
Post hoc: the real-text decile results (A1 7.07, A2-A4 about 5.0) are already known, so this is a check, not a
confirmatory test. Reviewer question: is the 29% energy-score gain just uncertainty, not multimodality? For a Gaussian
target, an ideal Gaussian sampler beats the best point predictor by 1 - 1/sqrt(2) = 29.3%.
1. Runs: the trained A1 heads, sgrid S seeds 1-3 (the seeds of the headline deciles). No training.
2. Calibration on the **val** split (first 3,000 val.jsonl documents, same windows and positions as the test eval):
   residuals r = z - yhat. (a) Primary: isotropic sigma^2 = mean of r^2 over positions and dimensions (Gaussian MLE).
   (b) Diagonal: sigma_d^2 = mean of r_d^2 per dimension. (c) Isotropic sigma minimizing the val energy score
   (grid of 0.5x to 1.5x of (a), step 0.05x).
3. Test: samples yhat + sigma * eps, 16 per position, energy score / s per span-entropy decile (4B judge), same kept
   positions as the paper, seed 0. Compared with A1 and A2-A4 means over seeds 1-3. Reported whatever it shows.

## Amendment 11 — one A1 M run for the noise baseline at M (2026-12-08 20:10), before any A1 M run exists
Approved by the user in chat ("run one A1 M seed after the evals"). Reason: A1 was dropped at M (Amendment 9 item 5), so
the Amendment 10 calibrated-noise baseline and the A3K8-vs-A1 decile comparison could not be run at M.
1. **Run:** A1, lam 0.1, mu 3e-5, size M, seed 1, 1B tokens, phase mgrid, the exact Amendment 9 recipe. Started after
   the M eval chain ends (one GPU job at a time). No replacement if it diverges (reported as diverged).
2. **Evals:** the same chain as the other M runs (latent deciles, test NTP, WikiText, BLiMP, LAMBADA, probes, Provo).
   Decile table with A1 and the three A3K8 runs: entropy_table_M_A1.json. Noise baseline exactly as Amendment 10 on this
   run: noise_baseline_M.json. The S files are not overwritten.
3. **Analysis:** single seed, so descriptive only: A1 + calibrated noise vs A3K8 (mean of seeds 1-3, and seed 1 alone)
   per decile. No CI and no H3 test for A1 at M (one seed). Reported whatever it shows.

## Reporting correction (2026-12-09, after the S and M results were seen)
- The original table ranked two-sided tests against zero to construct intervals labeled "Holm CI." Those
  intervals were inappropriate for equivalence. The corrected S analysis keeps the paired outcome and the
  +/-0.02-nat margin. It reports ordinary 95% intervals and simultaneous Bonferroni intervals for four
  comparisons (98.75% per comparison). The Holm sensitivity check adjusts the larger of the two one-sided
  equivalence p-values for each head and uses a family-level cutoff of 0.025 to retain the planned 95%
  interval criterion. Both analyses give the same stable-pair verdict.
- The paper reports sensitivity analyses including flagged runs for both the initial cohort and all available
  pairs. The divergence rule, training runs, checkpoint selection, and the original hypotheses are unchanged.
- The in-mode sample fraction and empirical total variation on the existing eight-mode checkpoints are
  post-hoc diagnostics. The re-scoring settings and per-seed results are saved with the paper.

## Amendment 12 — mixture vs Gaussian NLL on text (2026-12-10), written before this comparison is computed
Requested by the user after a critical review (W3: no direct test of multimodality on text). The per-position NLL of
A2 and A3 is computed by the decile eval (CLAUDE.md §7 lists it) and stored in the latent_*.npz files, but it was
never reported or examined as a comparison; this amendment fixes the test before doing so.
1. **Runs:** sgrid S, A2 (Gaussian, lam 0.03) and A3 K=8 (mixture, lam 0.1), 4B-judge span-entropy deciles, the
   433,679 kept positions of the paper. Pairs by seed where both runs are non-diverged (seeds 1 and 3; A2 seed 2
   diverged). A3 seed 2 is reported alone.
2. **Score:** normalized NLL, NLL(z) - 64 log s, per position (lower is better). Gap = NLL_A2 - NLL_A3 (positive =
   the mixture fits the targets better).
3. **Tests, per seed pair:** (a) mean gap over all kept positions; (b) gap in decile 10 minus gap in decile 1.
   95% CIs by bootstrap over the 3,000 documents (2,000 resamples, seed 0). These CIs cover test-set sampling only,
   not training variance; with two pairs, agreement of the two pairs is required for any claim.
4. **Reading, fixed now:** if (a) is above 0 in both pairs, the mixture density fits the text targets better than a
   diagonal Gaussian, i.e. the targets have non-Gaussian structure; this is necessary but not sufficient evidence of
   multimodality (heavy tails or skew would also give it). If in addition (b) is above 0 in both pairs, the advantage
   grows with ambiguity, which supports the ambiguity reading. If (a) includes 0 or is negative in either pair, there
   is no evidence on text of structure beyond a Gaussian. Caveats reported with the result: each run has its own EMA
   target (normalized by s), and the two heads use different lambda.

## Amendment 13 — target-mode check on text (2026-12-10), written before any score is computed
Requested by the user after the review: the text null (energy-score gain = calibrated noise; NLL advantage of the
mixture largest at the least ambiguous positions) has two explanations the paper cannot separate: the heads miss modes
that exist, or the span targets have no separate modes. Already seen when this was written: a 6-position smoke test of
the sampler only (samples look like plausible continuations; no cluster score computed). Code: scripts/target_modes.py.
1. **Positions:** 200 random kept test positions (rng seed 0) in each of span-entropy deciles 1, 5 and 10 (4B judge,
   the paper's edges).
2. **Samples:** 64 continuations per position from Qwen3.5-4B-Base (same revision), full context of the window, plain
   ancestral sampling at temperature 1, 10 new tokens; the first 4 GPT-2 tokens of each are the sampled span (a sample
   with fewer than 4 is dropped). Check: the true continuation re-tokenized alone must give the true span.
3. **Embedding:** each sampled span through the trained EMA target encoder exactly as in training (span_only,
   mean-pooled, frozen P), divided by the run's target scale s. Encoders: A3K8 seeds 1, 2, 3 (the mixture's own targets).
4. **Score:** clustering gap = k-means (k = 8, the mixture's K; 10 inits) R^2 of the sample embeddings minus the mean
   R^2 of 10 Gaussian sets with the same n, mean and covariance. Primary: on the distinct spans only (repeats of one
   span are not separate modes); positions with fewer than 16 distinct spans are skipped and their fraction reported.
   Secondary: the gap on all 64 samples, D10 minus D1, number of distinct spans, mass of the most frequent span.
   95% CIs by bootstrap over documents.
5. **Reading, fixed now:** if the primary gap in decile 10 is above 0 (CI excluding 0) for all three encoders, the
   targets at ambiguous positions have cluster structure beyond a Gaussian, so modes exist and the text null points to
   the heads or the score. If the CI includes 0 or lies below 0 for all three, the span target does not separate the
   continuations into modes beyond a Gaussian, which explains the text null and points to the target design. Mixed
   results across encoders are reported as inconclusive. Caveats reported with the result: reference-model samples
   stand in for the true continuation distribution; 64 points in 64 dimensions; k fixed at 8.
- **Correction, 2026-12-10, before the full run.** The planted self-check of the score failed: on pure Gaussian data
  the gap was -0.05 (null drawn from the sample covariance is too clusterable). The code path had been run once on the
  6 smoke-test positions (2 per decile, numbers printed, not used). Fix chosen on synthetic Gaussian data only
  (isotropic, random and power-law covariance; n = 64 and 24): iterated parametric-bootstrap correction, gap =
  R2(X) - 2 R2(Y) + R2(Y2), residual bias -0.011 to -0.001 at n = 64 and -0.046 to -0.013 at n = 24, and 0.21 for 8
  planted clusters at n = 64. Ledoit-Wolf shrinkage was rejected (bias up to +0.055, anti-conservative). Minimum for
  the distinct-span gap raised from 16 to 32 spans because of the small-n bias. Everything else unchanged.

## Amendment 14 — cross-family reference model (2026-12-10), written before any of its computation
Requested by the user: both reference models so far are Qwen, so judge agreement could reflect one model family.
Third reference model: ibm-granite/granite-3.3-2b-base (revision c15dc681f4b2aeb4e576cdaae5434edfc17ed14d; IBM, Apache-2.0,
2.5B parameters, base model, not gated), chosen before any computation as the open, ungated base model of a different
family closest in size to the two Qwen judges. Not chosen: SmolLM3-3B-Base (trained on FineWeb-Edu itself), Gemma 3 and
Llama 3.2 (gated), 7-8B models (do not fit with 1,024-token windows in 16 GB). Exactly the Amendment 6 procedure:
(1) on the same 3,000 test windows, Spearman of span entropy between Granite and Qwen3.5-4B at positions kept by both,
and fraction in the same / within one decile (scripts/judge_agreement.py, BTC_PAIR=qwen35_4b,granite33_2b);
(2) the entropy-decile table of the S grid (seeds 1-3, non-diverged) recomputed with Granite deciles;
(3) Peelle Spearman for Granite. Reported next to the 1.7B results whatever they show; the headline stays the 4B judge.
**Reading, fixed now** (0.8 is an arbitrary line chosen before seeing anything): the buckets are called robust across
model families if the span-entropy Spearman with the 4B judge is >= 0.8 AND, with Granite deciles, every distributional
head's energy score is below the squared-error head's in every decile AND every distributional head's spread is higher
in decile 10 than in decile 1. Otherwise the paper states that the buckets depend on the reference family and how.
