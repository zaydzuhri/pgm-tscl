# SFT setting: results and conclusion (Dec 17, 2026)

The teachers' models and equations are in research/sft_methods.md.

Short version: in SFT, no teacher beats ordinary SFT, and the experiments show why. Across all reasonable level
mixtures, the best one is only 0.4 points above uniform sampling, which is inside seed noise. So even a perfect
teacher that chooses level mixtures has almost nothing to gain. The same holds for easy-to-hard curricula and
for long addition (the TSCL paper's task). A teacher does help when part of the data is corrupted: there the
Kalman transfer teacher beats ordinary SFT by 4 points, and TSCL's own teachers fail (section "Other SFT
settings").

## Setup
- Student: Qwen3-0.6B-Base, which scores 26.2 on the full MATH test (5,000 problems, greedy decoding).
- Training data: the DART-Math pool (MATH train problems with generated solutions), split into 5 buckets by MATH
  level. We switched to it because SFT on the 7,500 human-written MATH solutions overfit
  (MATH-500: 27.2 -> 17.2 after 1,500 steps).
- Training: `train.py`, 1,000 steps x 32 examples, lr 1e-5, 5% warmup, bf16 mixed precision, 2 seeds per config.
- Teacher: every 10 steps it observes the validation loss of each level (32 held-out problems per level) and sets
  the level mixture for the next 10 steps. Configs are in `configs/pgm/`, results in `results/pgm_eval.jsonl`.
- Evaluation: full MATH test, greedy decoding, about ±0.7 points sampling error per evaluation.

## Results (full MATH test accuracy, mean ± standard error over 2 seeds)
| mixture or teacher | L1 | L2 | L3 | L4 | L5 | all |
|---|---|---|---|---|---|---|
| hard only (L4 + L5), fixed | 77.9 | 60.5 | 49.2 | 35.0 | 16.5 | 41.6 ± 0.1 |
| proportional to bucket size (ordinary SFT) | 78.7 | 61.7 | 49.1 | 34.3 | 15.7 | 41.5 ± 0.4 |
| Kalman teacher, full transfer matrix | 79.7 | 61.1 | 48.6 | 34.2 | 15.8 | 41.4 ± 0.0 |
| uniform over levels | 80.8 | 62.2 | 48.4 | 33.5 | 15.0 | 41.2 ± 0.3 |
| Kalman teacher, TSCL's absolute learning progress | 78.3 | 61.4 | 47.9 | 33.8 | 15.1 | 40.9 ± 0.4 |
| TSCL Online, greedy, absolute learning progress | 76.9 | 61.1 | 47.7 | 32.2 | 16.3 | 40.6 ± 0.4 |
| easy only (L1 + L2), fixed | 78.3 | 61.1 | 45.8 | 30.2 | 13.4 | 39.0 ± 0.7 |

For comparison, ordinary SFT for 3,000 steps (same lr, 20% warmup) reaches 43.0.

An earlier round with the TSCL paper's teachers (Online, Window, Sampling; validation accuracy as the score;
3,000 steps, 1 seed, MATH-500) gave the same picture: Online 41.8, plain SFT 41.6, Sampling 40.8,
Window with Boltzmann 40.4, Window greedy 36.6. One MATH-500 evaluation varies by about ±2 points.

## Analysis
1. **There is almost no room for a level-mixture teacher to win.** The fixed mixtures measure how much the level
   mixture can matter. Leaving out easy-only, every mixture lands between 41.2 and 41.6. That spread of 0.4 points is
   smaller than the difference between the two seeds of proportional (0.8) or uniform (0.7). Showing a 0.4 point gain
   would take many more seeds than we can afford. Only a clearly bad mixture (easy only, -2.2 points) has a
   visible effect.
2. **Transfer between levels is one-directional.** Training only on hard problems keeps accuracy on easy test
   problems almost unchanged (L1 77.9 vs 78.7 for proportional) and helps L4 and L5 slightly. Training only on easy
   problems hurts L3 to L5 by 2 to 4 points. So hard problems teach what easy problems teach, but not the reverse.
3. **The Kalman teacher with a transfer matrix learns this, but it doesn't help much.** It starts near uniform and
   moves toward hard levels (seed 0, last quarter of training: 47% L5, 0% L1). It ties with the best fixed mixture.
   It doesn't beat that mixture, because the best mixture itself barely beats doing nothing.
4. **TSCL's learning-progress signal picks the wrong levels.** The validation loss falls fastest on L1 early on, so
   TSCL Online puts 88% of the first quarter of training on L1. That is close to the easy-only mixture, and it costs
   about a point compared with ordinary SFT. The greedy teachers from the earlier round behaved the same way: they
   put about 92% of each window on one level, chosen from noisy changes in the score.
5. **The amount of training matters more than the mixture.** Going from 1,000 to 3,000 steps of ordinary SFT
   adds 1.5 points (41.5 -> 43.0), more than any mixture or teacher. This agrees with the literature: Dong et al.
   2023 find that the amount of SFT data matters more than the mixing ratio, and Jia et al. 2025 find that no SFT
   curriculum strategy dominates for math.
6. **Why SFT differs from GRPO.** In SFT every example gives a useful gradient, and solutions at all levels teach
   the same skills and answer format. In GRPO, a problem whose 8 answers are all right or all wrong gives no
   gradient, so problem choice decides how much of each batch is wasted. That is why the GRPO setting is the more
   promising one for a teacher.

## Conclusion for the report
In SFT of a 0.6B model on MATH, the difficulty-level mixture has at most about 0.4 points of headroom over
uniform sampling, which is below seed noise. Neither the TSCL paper's teachers nor our Kalman teachers beat
ordinary SFT. The Kalman teacher with a transfer matrix recovers the correct structure (hard levels transfer to
easy ones, not the reverse), and TSCL's learning-progress signal is drawn toward the easy level. We present this as
a measured negative result, together with the headroom analysis, and focus the remaining work on GRPO.

## Other SFT settings (Dec 17-18)
We checked whether the conclusion is specific to level mixtures on MATH. Details and per-run numbers are in
notes.md ("SFT experiments, night of Dec 17-18").

| setting | what was compared | result |
|---|---|---|
| MATH, easy-to-hard curricula (1 seed each) | a window over levels moving from level 1 to level 5, and the reverse | 41.8 and 41.6, the same as proportional (41.5) |
| Long addition, 4 to 32 digits (the TSCL paper's task; 1 seed each) | uniform, TSCL Online, TSCL Sampling, two Kalman teachers, short-to-long | all 94-95% at step 1000; every length is learned together |
| Multiplication, 1 x 1 to 8 x 8 digits (1 seed each) | same teachers | all 26-27%; 3 x 3 digits and more are not learned in the budget |
| MATH plus corrupted examples (problems paired with another problem's solution) | see below | the Kalman transfer teacher is the best method |

With one corrupted bucket as large as all clean data (MATH test accuracy, 3 seeds unless noted):
ordinary SFT on all data 36.9; uniform over the 6 buckets 40.8; TSCL Online 26.5 and 39.4 (2 seeds);
TSCL Online with a target reward 40.0 (1 seed); Kalman transfer teacher 41.0; clean data only 41.5.
With the corrupted examples split into 5 buckets (so uniform sampling also trains 50% on them; 3 seeds unless
noted): uniform 37.3; TSCL Online 39.2; TSCL Online with a target reward 39.9; Kalman transfer teacher
40.4 (40.4, 40.4, 40.3). Figure: research/figures/sft_noisy.png.

So, in SFT, a teacher choosing among buckets helps only when some buckets hurt the model. This matches Wu, Dyer
and Neyshabur (ICLR 2021), who find that curricula give marginal gains on clean data and help with noisy labels
or a short training budget. In that case the teacher must measure progress on the target: TSCL's learning
progress on each bucket's own score is drawn to the corrupted buckets, because their loss keeps falling as the
model learns the style of solutions. The Kalman teacher models the effect of each bucket on the target levels
(the transfer matrix) and learns a negative effect for every corrupted bucket.

## Data efficiency: does any teacher get there earlier? (Dec 18)

The 1,000-step runs only have MATH test accuracy at the end, so earlier progress is measured on the validation
loss of the clean levels (weighted like the MATH test set, every 50 steps, mean over seeds). The table gives the
steps each method needs to reach the baseline's loss at steps 250 / 500 / 750 / 1000 (linear interpolation;
"-" means never within 1,000 steps). Late in training the loss falls by about 0.0008 per 100 steps and the seeds
of one method differ by about 0.001, so differences under about 100 steps are seed noise.

| setting (baseline) | method | steps to reach the baseline's loss at 250 / 500 / 750 / 1000 |
|---|---|---|
| MATH (ordinary SFT) | fixed hard levels | 217 / 464 / 758 / - |
| | hard to easy (1 seed) | 202 / 483 / 682 / 880 |
| | uniform | 264 / 527 / 818 / - |
| | Kalman transfer | 302 / 530 / 766 / - |
| | Kalman, Bayesian TSCL Online | 349 / 574 / 880 / - |
| | TSCL Online | 416 / 620 / - / - |
| 1 corrupted bucket (uniform) | ordinary SFT | 444 / 766 / - / - |
| | Kalman transfer | 274 / 480 / 690 / 764 |
| | TSCL Online (2 seeds) | 944 / - / - / - |
| | TSCL target reward (1 seed) | 539 / 566 / 822 / - |
| 5 corrupted buckets (uniform) | Kalman transfer | 272 / 449 / 595 / 620 |
| | TSCL Online | 564 / 591 / 711 / 790 |
| | TSCL target reward | 454 / 485 / 560 / 612 |

- Clean MATH: no teacher is ahead of ordinary SFT at any point. TSCL Online is behind all the way (it spends the
  first part of training on level 1). Hard to easy is about 60 steps ahead at the end, from 1 seed, within noise.
- With corrupted buckets the Kalman transfer teacher reaches uniform sampling's final loss in 764 steps (1
  corrupted bucket) and 620 steps (5 corrupted buckets), so 24% and 38% fewer steps. It reaches ordinary SFT's
  final loss (1 corrupted bucket) at step 550. TSCL with a target reward catches up with it after about 600
  steps in the 5-bucket case.

The 3,000-step TSCL Online runs (Boltzmann, accuracy score, every 10 / 50 / 100 / 200 steps) and ordinary SFT
have accuracy on 500 MATH test problems every 200 steps (1 seed each; one point has a standard error of about
2.2 points):

| run | mean accuracy, steps 200-2000 | mean accuracy, steps 2200-3000 | evaluations above ordinary SFT at the same step |
|---|---|---|---|
| ordinary SFT | 39.9 | 42.4 | |
| TSCL every 10 steps | 38.4 | (running) | 3 of 10 |
| TSCL every 50 steps | 38.0 | 40.2 | 2 of 15 |
| TSCL every 100 steps | 38.2 | 39.4 | 2 of 15 |
| TSCL every 200 steps | 38.7 | 40.4 | 1 of 15 |

TSCL is 1 to 2 points below ordinary SFT for the whole run, whatever the update frequency. Every run, ordinary
SFT included, is near its early best at step 200, drops by 3 to 5 points while the learning rate warms up to its
peak (step 600), and recovers after.

On addition and multiplication (1 seed each, accuracy every 100 or 200 steps), the methods differ only at the
first evaluation: on addition the Kalman transfer teacher is at 78.8% at step 100 (uniform 72.2%, TSCL Online
73.2%), on multiplication the Kalman learnability teacher is at 23.3% at step 200 (uniform 21.6%). From the
third evaluation on, all are within about 1 point, except short-to-long, which is behind on addition until step 600.

## Ablations at 3,000 steps: final MATH test accuracy (Dec 19, 08:00)

Setting: 3,000 steps, learning rate 1e-5 with 20% warmup, TSCL Online with Boltzmann policy and validation
accuracy as the score, teacher every 50 steps unless noted. Full MATH test set (5,000 problems, standard error
about 0.7 points per run). Seed 0 of ordinary SFT and of TSCL every 50 steps are the older runs
`sft_qwen_dart_math_3000_lr1e5_wu02` and `tscl_online_qwen_dart_math_3000_lr1e5_wu02` (same settings, older code).

| run | seeds | MATH test | mean |
|---|---|---|---|
| ordinary SFT, batch 32 | 3 | 43.0, 42.0, 42.1 | 42.3 |
| TSCL every 10 steps | 1 | 41.9 | 41.9 |
| TSCL every 50 steps | 3 | 41.9, 41.5, 42.7 | 42.0 |
| TSCL every 100 steps | 3 | 41.8, 42.0, 42.3 | 42.0 |
| TSCL every 200 steps | 3 | 42.1, 41.9, 41.6 | 41.9 |
| TSCL, subjects as buckets | 3 | 42.7, 42.0, 42.5 | 42.4 |
| TSCL, validation accuracy and loss as the score | 3 | 41.6, 41.6, 42.0 | 41.8 |
| ordinary SFT, batch 64 | 3 | 43.4, 43.7, 43.0 | 43.3 |
| TSCL, batch 64 | 3 | 42.9, 42.9, 43.8 | 43.2 |
| ordinary SFT, batch 128 | 2 of 3 | 44.0, 43.7 | 43.9 |
| TSCL, batch 128 | 0 of 3 | running | |
| batch 256, both | 0 of 3 | running | |

With 3 seeds, the standard error of a mean is about 0.3 points, so differences under about 0.8 points between
two rows are not significant. No TSCL variant beats ordinary SFT. The update frequency, the buckets and the
score make no measurable difference. Larger batches (with the same number of steps, so more data) help both
ordinary SFT and TSCL by about the same amount. Means are computed from the unrounded accuracies.

Figure: `research/figures/sft_ablations.png` (`uv run research/plots.py sft_ablations --out research/figures/sft_ablations.png`),
MATH-500 accuracy every 200 steps from step 0 (the base model, 27.2%) for the four ablations. Every run, ordinary SFT included, peaks early
(step 200), drops by 3 to 5 points while the learning rate warms up to its peak at step 600, and then recovers.
No TSCL variant is consistently above ordinary SFT at any point of training.
