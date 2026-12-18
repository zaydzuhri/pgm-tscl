# Research log: TSCL teachers for Qwen3-0.6B-Base on MATH (Dec 17, 2026)

All accuracies are on the full MATH test set (5,000 problems, greedy decoding, about ±0.7 points sampling error per
evaluation), mean ± standard error over seeds. Result files: `results/pgm_eval.jsonl` (SFT), `results/grpo_eval.jsonl`
(GRPO). Tables: `python research/summarize.py [--eval results/grpo_eval.jsonl --runs runs/grpo]`.

## SFT (train.py, DART-Math pool bucketed by MATH level, 1,000 steps x 32 examples, lr 1e-5)
Full analysis and conclusion: `research/sft_conclusion.md`.
The teacher observes minus the per-level validation loss every 10 steps (`teacher_score=loss`).

| mixture or teacher | seeds | test accuracy |
|---|---|---|
| hard only (L4 + L5), fixed | 2 | 41.6 ± 0.1 |
| proportional (ordinary SFT) | 2 | 41.5 ± 0.4 |
| Kalman teacher, full transfer matrix (`kalman_full_loss`) | 2 | 41.4 ± 0.0 |
| uniform over levels | 2 | 41.2 ± 0.3 |
| Kalman teacher, TSCL's absolute learning progress (`kalman_trend_abs_loss`) | 2 | 40.9 ± 0.4 |
| TSCL Online, greedy, absolute progress (`online_greedy_abs_loss`) | 2 | 40.6 ± 0.4 |
| easy only (L1 + L2), fixed | 2 | 39.0 ± 0.7 |

- In SFT, the level mixture matters little: every mixture except easy-only lands within about a point. This matches
  the literature on SFT curricula (Jia et al. 2025, Dong et al. 2023).
- TSCL's learning-progress signal favors easy levels, where the loss falls fastest, and costs about a point.
- The Kalman teacher with a transfer matrix explores, learns that hard levels transfer, and matches the best fixed
  mixtures. It does not beat them, and no mixture we found does.

## GRPO (train_grpo.py, TRL + vLLM, from the SFT model `sft_qwen_dart_math_3000_lr1e5_wu02`)
Setup: 200 steps x 32 problems x 8 answers, lr 1e-6, binary correctness reward, 7,500 MATH train problems. The
teacher observes the success rate of the sampled answers per bucket (free), every 2 steps. The starting model scores
43.0 (MATH-500 44.4).

| teacher (level buckets) | seeds | test accuracy |
|---|---|---|
| uniform | 2 | 45.1 ± 0.6 |
| Kalman learnability, proportional action | 1 | 44.7 |
| Kalman, TSCL's progress signal | 2 | 44.6 ± 0.4 |
| proportional (ordinary GRPO) | 1 | 44.2 |
| TSCL Online greedy | 2 | 44.2 ± 0.2 |

- GRPO at lr 1e-6 for 200 steps gains only about 1.5 points, so teacher differences are within noise.
  Learning-rate tests (3e-6, 1e-5) are running.
- The Kalman learnability teacher (Thompson sampling on p(1-p) over levels) lowers the fraction of groups whose 8
  answers all get the same reward from about 0.45 to about 0.37. Those groups give GRPO no gradient.

## Why problems instead of levels (offline analysis, `research/difficulty_analysis.py`)
We sampled 8 answers (temperature 1) for each of the 7,496 train problems with the starting model.
- 32% of problems are never solved and 11% always solved, so only 56.5% give GRPO a gradient.
- By level, the informative share is L1 57%, L2 69%, L3 70%, L4 62%, L5 36%. The best level choice can raise the
  informative share to about 70% at most.
- The success rate of a problem is predictable from features (cross-validated ridge R^2; noise ceiling 0.89):

| features | R^2 | informative share among the top 25% by predicted p(1-p) |
|---|---|---|
| level | 0.31 | 0.70 |
| level x subject | 0.49 | 0.75 |
| level x subject + text lengths | 0.56 | 0.79 |
| + embedding (64 PCA dims of the model's mean hidden state) | 0.62 | 0.84 |
| + the model's loss on the reference solution | 0.63 | 0.84 |

- These numbers motivated the per-problem teacher (`ProblemRegressionTeacher` in `pgm_teachers.py`, teacher name
  `problem_kalman`, `teacher_unit="problem"`). It is a hierarchical linear-Gaussian model:
  - **Shared part:** a Bayesian linear regression of each problem's success rate on its features, with weights that
    drift over training, tracked exactly by a Kalman filter.
  - **Per-problem part:** each problem has its own deviation from the regression, with its own Gaussian posterior.
  - **Action effect:** training on a problem is expected to raise its success rate (`self_effect`).
  - **Selection:** each problem's probability is proportional to E[p(1-p)]^4, which concentrates on the problems
    most likely to give signal.
- In a replay with the measured success rates as ground truth, it reaches a 75-83% informative share after about
  40 rounds, against 46% for random sampling in the same replay.

## Related work for the GRPO part (see literature_review.md, section 5)
MoPPS (per-problem Beta posteriors), InSight (Beta posteriors and mutual information), PCL (value model), GPS
(variational model over embeddings, closest to ours), Goldilocks (a 0.6B selector). None uses a Kalman-filtered
regression with Thompson sampling or proportional selection. Their gains on small models are mostly speed, with
final-accuracy gains of a few tenths of a point.

## GRPO from the SFT model: per-problem teachers (lr 1e-6, 200 steps, snapshots every 50 steps, 2 seeds each)
| config | step 50 | step 100 | step 150 | step 200 | no-gradient groups |
|---|---|---|---|---|---|
| proportional (`proportional_snapshots`) | 42.9 | 43.7 | 44.0 | 44.4 ± 0.2 | 0.45 |
| per-problem Kalman, all features (`problem_kalman`) | 42.9 | 43.8 | 44.1 | 45.1 ± 0.1 | 0.21 |
| per-problem Kalman, level x subject only (`problem_kalman_cells`) | 43.0 | 43.8 | 44.3 | 45.0 ± 0.1 | 0.22 |

- The per-problem teachers halve the no-gradient groups, and they end about 0.7 points above proportional while
  processing about 10% fewer tokens (22.5M vs 25M), because their answers are shorter.
- Caveat: uniform over levels (first batch) also reached 45.1 ± 0.6 without fewer no-gradient groups, so with 2
  seeds this is not yet a clear win. Learning rates 3e-6 (45.0 at step 200, 1 seed) and 1e-5 (collapse to 13.4)
  did not raise the ceiling of GRPO from the SFT model.

## GRPO from the base model (main comparison)
Qwen3-0.6B-Base scores 26.2. Every config reaches about 47-48 by step 50, so most early gains come from fast
format learning that any data gives. 32 problems x 8 answers per step, lr 1e-6, 200 steps (0.85 of an epoch).

### Results at 19:30 on Dec 17 (mean MATH test accuracy over seeds, number of seeds in brackets)
| config | step 50 | step 100 | step 150 | step 200 | tokens per step |
|---|---|---|---|---|---|
| proportional (random problems) | 47.7 (5) | 48.8 (5) | 49.8 (5) | 50.6 (5) | 171k |
| uniform over levels | 47.8 (2) | 48.7 (2) | 49.7 (2) | 50.6 (2) | 159k |
| per-problem Kalman, all features | 47.8 (5) | 49.0 (5) | 49.9 (5) | 50.4 (5) | 155k |
| per-problem Kalman, level x subject only | 47.8 (3) | 48.5 (3) | 49.4 (3) | 50.6 (3) | 153k |
| Kalman learnability over levels | 47.9 (2) | 49.0 (2) | 50.3 (2) | 50.1 (2) | 158k |
| TSCL Online (greedy, absolute slope) | 47.9 (2) | 48.4 (2) | 49.7 (2) | 50.1 (2) | 152k |
| per-problem Beta (MoPPS-like) | 47.0 (3) | 48.6 (3) | 49.4 (3) | 50.0 (3) | 169k |
| SEC (Chen et al. 2025) | 47.1 (1) | 49.3 (1) | 50.7 (1) | 50.2 (1) | 154k |
| Knapsack allocation of answers | 47.8 (1) | 48.9 (1) | 48.8 (1) | 49.4 (1) | |
| gradient-transfer teacher | 48.1 (1) | 49.1 (1) | 49.3 (1) | 50.1 (1) | 165k |
| hints, random (level x hint ratio) | 39.6 (1) | 45.7 (1) | 47.4 (1) | running | |
| hints, Kalman learnability | 46.5 (1) | 47.7 (1) | 49.6 (1) | running | |
| cost-aware per-problem Kalman | 47.5 (1) | running | | | 117k (first 88 steps) |

- At equal steps no teacher is better than random problems: the spread between configs at step 200 (49.4 to
  50.6) is about the seed spread of one config (proportional: 50.2 to 51.0).
- Offline success rates of the base model (8 samples per train problem): mean 0.10, never solved 59%, informative
  41% (L1 79% ... L5 16%). R^2 ceiling 0.58; level x subject 0.27, all features 0.37.

### Efficiency (research/efficiency.py)
Interpolated threshold crossings of the mean curve (tokens to reach 47/48/49/50%) move a lot with seed noise:
SEC gets 0.69 at 50% from one seed's 50.7 at step 150. The curve-shift fit uses every snapshot of every seed:
each config's accuracy-vs-log-tokens curve is the proportional curve shifted by a token ratio r. With snapshots
from step 50 on (r < 1 is better, 95% bootstrap interval over seeds):

| config | seeds | r |
|---|---|---|
| per-problem Kalman, all features | 5 | 0.87 [0.75, 1.03] |
| Kalman learnability over levels | 2 | 0.89 [0.73, 1.10] |
| uniform over levels | 2 | 0.95 [0.83, 1.14] |
| per-problem Kalman, level x subject | 3 | 0.95 [0.85, 1.07] |
| TSCL Online | 2 | 0.98 [0.77, 1.32] |
| SEC | 1 | 0.83 (interval does not cover its own seed noise) |
| gradient-transfer teacher | 1 | 1.06 |
| per-problem Beta (MoPPS-like) | 3 | 1.18 [0.93, 1.59] |

So the teachers that predict success save 10-15% of tokens, by picking fewer hopeless problems (whose answers are
long and often truncated at 1,024 tokens), and the saving is not significant with 5 seeds.

### Round 2: SEC, Knapsack allocation, gradient-transfer teacher (1 seed each)
- SEC (alpha 0.2, tau 1.0, levels as arms, the paper's 3B math settings): final 50.2. Its paper's own MATH500 gain
  is 0.4 points at 3B and negative at 7B.
- Knapsack allocation (random problems, the per-problem Kalman teacher splits 256 answers per step; 2 to 64 per
  problem): final 49.4. After step 20, 25% of problems get 2 answers (89% of them give no gradient), 43% get 10-16.
- Gradient-transfer teacher (Kalman-filtered gradient sketches per level, action = predicted improvement of the
  whole training distribution): final 50.1. The estimated cosine between level gradients is positive for every
  pair (0.02 to 0.30) and largest for adjacent levels, so it stays close to uniform (probabilities 0.13 to 0.25).

### Hints (partial reference solutions in the prompt, as in QuestA; Dec 17)
A task is level x hint ratio (0, 25% or 50% of the reference solution before its final sentence), 15 tasks.
Base model, 8 answers each on 600 random train problems (research run, not in the repo):

| hint | success | solved at least once |
|---|---|---|
| none | 10.5% | 40.7% |
| 25% | 9.4% | 38.2% |
| 50% | 12.8% | 45.0% |
| 75% | 17.0% | 53.8% |

The 0.6B base model mostly does not use a partial solution (with 75% given it often still goes off track), so
hints do not make hard problems learnable. Training on random hints hurts early (39.6 at step 50); with the Kalman
learnability teacher choosing tasks it is closer to random problems without hints but still behind.

### 600-step runs (3 seeds each, finished 21:50)
| step | 300 | 400 | 500 | 600 |
|---|---|---|---|---|
| random problems | 51.7 | 51.8 | 52.1 | 52.2 (52.6, 51.7, 52.3) |
| per-problem Kalman | 51.4 | 51.5 | 52.7 | 52.9 (52.7, 53.2, 52.7) |

Token ratio over the 600 steps: 0.78 [0.67, 0.98]. Share of problems with no gradient, random problems: 0.48 /
0.54 / 0.56 over steps 1-200 / 201-400 / 401-600; per-problem Kalman: 0.23 / 0.27 / 0.27.

### Ablations of the cost-aware teacher (1 seed each, Dec 17 evening)
| config | step 50 | step 100 | step 150 | step 200 | r |
|---|---|---|---|---|---|
| length only (no success model) | 48.1 | 49.8 | 50.1 | 50.0 | 0.57 |
| cost-aware, base-model embeddings | 47.8 | 48.3 | 48.9 | 50.3 | 0.90 |

Length only: 112k tokens per step, 40% no-gradient problems, levels 0.26 / 0.35 / 0.17 / 0.13 / 0.09 in the first
150 steps, 51% of draws repeat a problem. Seeds 1-2 of both are running, plus `short_problems_base` (fixed
sampling by (1 / reference tokens)^4, no model).

### Ablations with all seeds (23:50)
| config | seeds | step 50 | 100 | 150 | 200 (seeds) | tokens per step | no-gradient | truncated | r |
|---|---|---|---|---|---|---|---|---|---|
| random problems | 5 | 47.7 | 48.8 | 49.8 | 50.6 (50.3-51.0) | 171k | 0.48 | 0.153 | 1 |
| per-problem Kalman | 5 | 47.8 | 49.0 | 49.9 | 50.4 (49.2-51.8) | 155k | 0.24 | 0.092 | 0.87 [0.74, 1.03] |
| cost-aware | 3 | 47.2 | 49.2 | 50.4 | 50.9 (50.6, 50.9, 51.3) | 125k | 0.24 | 0.058 | 0.63 [0.55, 0.76] |
| cost-aware, base-model embeddings | 3 | 47.9 | 49.3 | 49.8 | 50.7 (50.3, 50.4, 51.2) | 128k | 0.24 | 0.056 | 0.70 [0.56, 0.90] |
| length only | 3 | 47.9 | 49.4 | 49.5 | 49.7 (48.9, 50.0, 50.3) | 101k | 0.55 | 0.044 | 0.68 [0.54, 0.94] |
| fixed short problems (no model) | 1 | 47.4 | 49.6 | 50.3 | 50.5 | 101k | 0.47 | 0.038 | 0.53 |

Submitted at 23:55: short-to-long ordering (200 steps), short problems seeds 1-2, and 600-step runs of the
cost-aware teacher (3 seeds), short problems (1) and short-to-long (1).

### Night of Dec 17-18: controls, Thompson sampling, Qwen3-1.7B (GRPO)
200 steps, token ratio r against random problems:

| config | seeds | step 200 (seeds) | r |
|---|---|---|---|
| cost-aware teacher | 3 | 50.9 | 0.63 [0.55, 0.76] |
| cost-aware teacher, Thompson sampling selection | 3 | 50.0 (51.0, 49.7, 49.4) | 0.68 [0.52, 0.95] |
| fixed short problems, no model ((1 / reference tokens)^4) | 3 | 50.4 (50.5, 50.3, 50.5) | 0.58 [0.52, 0.70] |
| short-to-long ordering of all problems | 1 | 50.1 | 0.89 |

Over 200 steps a fixed preference for short problems is as efficient as the learned teacher. The 600-step runs
(cost-aware x3, fixed short problems, short-to-long, Thompson) test whether the learned teacher keeps improving.
Thompson selection trains on shorter problems than the power rule (median reference solution 82 tokens vs 103)
and has more no-gradient problems (35% vs 23%). With 3 seeds it is no better than the power rule (the first seed
was lucky), so it is dropped; its 600-step run finishes as a data point.
Qwen3-1.7B-Base (200 steps, 3 seeds each, same teacher settings and problem features as for 0.6B):

| config | step 50 | 100 | 150 | 200 (seeds) | tokens per step | no-gradient | truncated | r |
|---|---|---|---|---|---|---|---|---|
| random problems | 60.7 | 62.5 | 63.2 | 64.0 (64.5, 64.3, 63.3) | 171k | 0.47 | 0.123 | 1 |
| cost-aware teacher | 61.1 | 61.6 | 62.6 | 63.8 (64.1, 63.3, 64.1) | 151k | 0.28 | 0.076 | 0.96 [0.80, 1.20] |

No gain at 1.7B: the teacher removes the same share of no-gradient problems and uses 12% fewer tokens per step,
but gains slightly less accuracy per step (seed 0 alone gave r = 0.91). The teacher's settings (prior on the
success rates, power 4, features from the 0.6B SFT model) were chosen for 0.6B and not changed.

### 600-step comparison (Dec 18, 03:50; short problems seeds 1-2, short-to-long and Thompson still running)
| step | 200 | 300 | 400 | 500 | 600 | tokens at 600 | r (600 steps) |
|---|---|---|---|---|---|---|---|
| random problems (3) | 50.7 | 51.7 | 51.8 | 52.1 | 52.2 | 98.3M | 1 |
| per-problem Kalman (3) | 50.8 | 51.4 | 51.5 | 52.7 | 52.9 | 94.2M | 0.78 [0.67, 0.98] |
| cost-aware (3) | 50.6 | 51.3 | 51.9 | 51.7 | 52.5 (51.9, 52.6, 53.1) | 80.5M | 0.70 [0.59, 0.92] |
| fixed short problems (1; seeds 1-2 at step 300: 50.7, 50.7) | 50.3 | 50.8 | 51.3 | 51.1 | 51.6 | 55.2M | never reaches 52 |
| short-to-long ordering (1) | 50.7 | 51.1 | 52.1 | 51.3 | | | |
| cost-aware, Thompson (1) | 49.8 | 50.6 | 50.9 | 51.4 | | | |
| TSCL Online over levels (1) | 50.6 | 50.3 | 51.2 | 51.1 | 52.2 | 96.9M | reaches 52.0 at 94.4M (random 78.0M) |

The fixed preference for short problems is cheap early but stalls below random problems; the learned teachers
keep improving. Tokens to reach 52.0: random 78.0M, per-problem Kalman 69.2M, cost-aware 71.1M.

Why the fixed rule stalls: share of trained problems whose 8 answers were all right / all wrong (no gradient
either way), all seeds so far:

| config | steps 1-200 | steps 201-400 | steps 401-600 |
|---|---|---|---|
| random problems | 0.14 / 0.34 | 0.27 / 0.26 | 0.30 / 0.26 |
| per-problem Kalman | 0.11 / 0.13 | 0.15 / 0.11 | 0.17 / 0.09 |
| cost-aware | 0.15 / 0.09 | 0.22 / 0.09 | 0.23 / 0.08 |
| fixed short problems | 0.38 / 0.07 | 0.66 / 0.04 | 0.73 / 0.04 |
| short-to-long ordering | 0.12 / 0.23 | 0.30 / 0.23 | 0.33 / 0.25 |

TSCL Online over levels (1 seed): no-gradient share 0.45 / 0.52 / 0.56, the same as random problems, and the
same final accuracy (52.2).
The short problems are soon always solved, so in the last 200 steps 77% of the fixed rule's problems give no
gradient. The learned teachers follow the Student's success rates and keep the no-gradient share near 25-31%.

## SFT experiments, night of Dec 17-18 (all 1 seed, 1,000 steps)
Question: was "no headroom for a teacher in SFT" specific to level mixtures on MATH?

Related work (checked Dec 18):
- Wu, Dyer, Neyshabur, "When Do Curricula Work?", ICLR 2021 (arXiv 2012.03107): on standard benchmarks
  curricula give marginal gains; they help with a limited training time or with noisy labels. Our SFT results
  match: no gain on clean data (MATH levels, curricula, addition), a large gain with corrupted data.
- Chen, Hu, Lourie, Cho, Re, "Aioli: A Unified Optimization Framework for Language Model Data Mixing", ICLR 2025
  (arXiv 2411.05735): most data-mixing methods assume a linear "mixing law" (how training on group j changes the
  loss of group i) and fail to beat stratified (uniform) sampling consistently; Aioli estimates the law's
  parameters online during the run. Our transfer-matrix Kalman teacher is a Bayesian (Kalman-filter) version of
  the same online estimation.

### Long addition (the TSCL paper's task, for the LLM; `dataset: addition`, configs/addition/)
"What is a + b?" with both numbers n digits long, answered directly; 8 buckets n = 4, 8, ..., 32; test 250 per n.
Before training (no few-shot examples): 4 digits 28%, 8 digits 64%, 12 digits 42%, 16 or more 0%.
Every length is learned within 100-300 steps, and all lengths improve together, so uniform sampling is as good as
any teacher (test accuracy at steps 100 / 200 / 300):
uniform 72 / 85 / 90; TSCL Online 73 / 86 / 90; TSCL Sampling 68 / 82 / 87; Kalman transfer teacher 79 / 84 / 90;
Kalman learnability 60 / 84 / 88; fixed short-to-long schedule 49 / 63 / 69. At step 1000 all are at 94-95%
(uniform 94.7, Kalman transfer 95.0, Kalman learnability 94.7, TSCL Online 94.7, short-to-long 93.9).
So even in the TSCL paper's own task, a pretrained LLM transfers between lengths so strongly that there is
nothing for a curriculum to do.

### Noisy data (configs/noisy/, `mismatched_ratio: 1.0`)
MATH levels plus a sixth bucket of corrupted examples (each problem paired with another problem's solution), as
large as all clean buckets together: ordinary SFT trains 50% on corrupted examples, uniform over buckets 17%.
The Kalman transfer teacher's objective is the clean levels' validation loss (weight 0 on the corrupted bucket).
At step 500, TSCL Online puts 92% of the batch on the corrupted bucket: its validation loss keeps falling (the
model learns the style of solutions), which TSCL reads as learning progress. The Kalman teacher puts almost
nothing there.

MATH test accuracy (number of seeds in brackets; corrupted share = share of training examples that were corrupted):

| method | 1 corrupted bucket (6 buckets) | corrupted share | 5 corrupted buckets (10 buckets) | corrupted share |
|---|---|---|---|---|
| ordinary SFT on all data | 36.9 (3: 36.4, 37.2, 37.1) | 0.50 | (same data) 36.9 | 0.50 |
| uniform over buckets | 40.8 (3: 40.7, 40.9, 40.7) | 0.17 | 37.3 (3: 36.3, 38.0, 37.6) | 0.50 |
| TSCL Online (abs. learning progress of each bucket's val loss) | 26.5, 39.4 (2) | 0.50, 0.28 | 39.2 (3: 38.6, 39.1, 40.0) | 0.27-0.41 |
| TSCL Online with a target reward (`online_target`) | 40.0 (1) | 0.47 | 39.9 (3: 40.1, 39.7, 39.9) | 0.05-0.47 |
| Kalman transfer teacher | 41.0 (3: 41.4, 41.1, 40.5) | 0.03-0.05 | 40.4 (3: 40.4, 40.4, 40.3) | 0.22-0.29 |
| clean data only (`sft_proportional`) | 41.5 (2: 41.9, 41.1) | 0 | 41.5 | 0 |

Figure: research/figures/sft_noisy.png.

- TSCL Online is drawn to corrupted buckets: their own val loss keeps falling (the model learns the style of
  solutions), which TSCL reads as learning progress, while the clean levels' val losses rise. Seed 0 ends near
  the base model (26.5). It also puts 70-85% of its clean examples on level 1.
- TSCL Online with a target reward (the change in the clean levels' val loss, credited to the bucket the round
  trained most, as in Graves et al. 2017's target prediction gain) still trains about half on corrupted data,
  but ends at 40.0-40.1, far above ordinary SFT with the same share. Its clean examples go almost all to one hard
  level (87-92% on level 4 or 5), and its corrupted examples come early in training, when they still lower the
  clean val loss (they teach the style of solutions); the corruption seems to hurt most late in training.
- The Kalman teacher learns the effect of each bucket on the clean levels (a negative value for every corrupted
  bucket) and stays near the clean-data result. With 5 corrupted buckets it needs about 600 steps to learn all
  five effects (29% corrupted overall, 1% in the last 100 steps).
- Against uniform sampling the gain is small with 1 corrupted bucket (uniform only trains 17% on it, +0.2) and
  clear with 5 (+3.1, 3 seeds each; seed spread 0.1 for the Kalman teacher, 0.9 for uniform).

### SFT: how often TSCL Online acts (3,000 steps, Boltzmann, val accuracy as the score; 1 seed each)
Teacher acting every 50 steps (the existing run) 41.9; every 100 steps 41.8; every 200 steps 42.1; every 10 steps
running (slow: val accuracy is measured every 10 steps). Ordinary SFT 43.0. Slower teacher updates don't bring
TSCL closer to SFT in a clear way.

### Easy-to-hard curricula on MATH (configs/curriculum/)
A window over levels moving from level 1 to level 5 during training (`moving_window`, width 1 level), and the
reverse. Easy to hard 41.8, hard to easy 41.6; proportional is 41.5 +- 0.4 (2 seeds), uniform 41.2. The order of
levels doesn't matter either, so the "no headroom" conclusion covers curricula as well as fixed mixtures.

### Multiplication (configs/multiplication/, n x n digits, n = 1..8, 2,000 steps)
Answering directly, the model doesn't learn 3 x 3 digits or more in this budget (3 x 3 reaches 10-15%, 4 x 4 and
more 0-2%), so only 1 x 1 and 2 x 2 change and no teacher can matter. Test accuracy at step 2000: uniform 25.9,
TSCL Online 26.8, TSCL Sampling 26.6, Kalman transfer 26.5, Kalman learnability 26.2, short-to-long 26.0.

### SFT: how often the teacher acts
See "SFT: how often TSCL Online acts" above (configs in `configs/teacher_every/`).

### DeepScaleR (dropped)
We briefly considered training on DeepScaleR (40k competition problems), where most problems are too hard and
selection should matter more. Dropped: it changes the training data, needs decontamination against the MATH test
set (434 problems share their first 60 characters with a test problem), and the 0.6B base model solves only 3.7%
of MATH level 5 answers, so competition problems would be almost all unsolvable.

### Cost-aware per-problem Kalman teacher (3 seeds, finished 20:25)
Mean over 3 seeds: 47.2, 49.2, 50.4, 50.9 at steps 50 to 200 (step 200 seeds: 50.6, 50.9, 51.3), 125k tokens per
step, 5.8% of answers truncated (random problems: 171k, 15.3%). Curve-shift token ratio r = 0.63 [0.55, 0.76]:
the first teacher that is clearly more efficient than random problems. Kalman learnability over levels with its
3rd seed: r = 0.91 [0.76, 1.07], step 200 mean 50.2.

First seed while running:
A second hierarchical regression on the same features predicts each problem's mean log answer length; problems
are sampled in proportion to (E[p (1 - p)] / expected tokens)^4, the learning signal per generated token. First 88
steps: 117k tokens per step (random problems 172k, per-problem Kalman 140k), answers 401 tokens on average (579),
6% truncated (20%), training reward 0.52 (0.28). Step 50: 47.5.

## Does a teacher need the student's current representation of a problem? (offline check, Dec 17)
Ridge regression of 8-sample success rates on problem features (5-fold cross-validation), crossing the model
whose success rates are predicted with the model whose embeddings are used:

| success rates of | embeddings of | R^2, all features | R^2, + full embedding | noise ceiling |
|---|---|---|---|---|
| SFT model | SFT model | 0.63 | 0.65 | 0.89 |
| SFT model | base model | 0.63 | 0.63 | 0.89 |
| base model | base model | 0.37 | 0.37 | 0.58 |
| base model | SFT model | 0.37 | 0.39 | 0.58 |

The embedding describes the problem, and another model's embedding works as well as the model's own. So a teacher
that refreshes embeddings from the current student during training would not predict better. We did not build it.
