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

## GRPO from the base model (main comparison, running)
Qwen3-0.6B-Base scores 26.2. Every config reaches about 47-48 by step 50, including proportional (47.1, 47.5, 48.5),
so most early gains come from fast format learning that any data gives. Step 100 so far: per-problem Kalman 48.9,
49.5, 49.1; proportional 48.8 (1 seed). 5 seeds for proportional and per-problem Kalman, 3 for the ablations.

### Base-model results at 16:00 on Dec 17 (mean test accuracy over seeds; seeds at step 200 in brackets)
| config | step 50 | step 100 | step 150 | step 200 | tokens per step |
|---|---|---|---|---|---|
| proportional (random problems) | 47.7 | 49.2 | 49.9 | 50.7 (50.4, 51.0) | 173k |
| uniform over levels | 47.8 | 48.7 | 49.7 | pending | 162k |
| per-problem Kalman, all features | 47.7 | 49.2 | 50.1 | 50.9 (50.7, 50.1, 51.8) | 151k |
| per-problem Kalman, level x subject | 47.8 | 48.5 | 49.4 | 50.7 (50.9, 50.4) | 155k |
| Kalman learnability over levels | 47.9 | 49.0 | 50.3 | 50.1 (50.5, 49.7) | 152k |
| TSCL Online (greedy, absolute slope) | 47.9 | 48.4 | 49.7 | 50.1 (51.0, 49.3) | 152k |
| per-problem Beta (MoPPS-like) | 47.0 | 49.0 | 49.4 | pending | 170k |

- The proportional baseline is good: +24.5 points in 200 steps (26.2 -> 50.7), well above our SFT model (43.0),
  and still rising at step 200 (200 steps x 32 problems is 0.85 of an epoch).
- At equal steps no teacher is clearly better than proportional. The per-problem Kalman teacher reaches the same
  accuracy with about 12% fewer tokens and about half the no-gradient groups.
- Offline success rates of the base model (8 samples per train problem): mean 0.10, never solved 59%, informative
  41% (L1 79% ... L5 16%). R^2 ceiling 0.58; level x subject 0.27, all features 0.37.
- Running: seeds 3-4 for proportional and per-problem Kalman; 600-step runs (about 2.5 epochs) for both, to see
  where the baseline plateaus; batch of 8 problems for 400 steps for both.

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
