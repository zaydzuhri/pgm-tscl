# TSCL reproduction: LSTM decimal addition

A from-scratch PyTorch reproduction of the decimal-addition experiment of Teacher-Student Curriculum
Learning (Matiisen et al. 2017, Sec 4.1.1, Figures 3 and 4; Appendix C). The point is to check that
TSCL, and our implementation of its teachers, works in the setting where the paper says it does,
before drawing conclusions from the LLM experiments in the parent folder.

The code mirrors the LLM code (`../train.py`, `../teachers.py`, `../data.py`) so the two can be
diffed: same config system, same training loop, same Teacher interface. The authors' Keras code
(github.com/tambetm/TSCL, `addition/`) was read for the details the paper leaves out, not copied.

## Run

```bash
cd reproduction
uv run python train.py --config configs/sampling.json                  # one run (~6 min alone on an RTX 8000)
uv run python train.py --config configs/window_greedy_abs.json --seed 1
./run_many.sh "0 1 2" sampling uniform combined                         # several runs at once on one GPU
uv run python plot.py                                                   # figures/ from runs/*/log.jsonl
```

There is one config per bar of the paper's Figure 3 (`configs/`). Each run writes
`runs/<config>_s<seed>/{config.json,log.jsonl,stdout.txt}`; `log.jsonl` has one `round` record per
Teacher timestep (per-task validation accuracy, the distribution used, the teacher's state) and an
`end` record with `solved_round`.

**Watching training:** runs log to the wandb project `pgm-tscl-addition`, grouped by config, with the
round (the paper's "epoch") as the x-axis:
- `round/val_acc`: accuracy on the whole validation set (solved at 0.99)
- `round/scores/<k>-digit`: per-task validation accuracy, which is what the Teacher observes
- `round/probs/<k>-digit`: the Teacher's distribution. A stacked area chart of these 9 metrics with
  smoothing is a live Figure 4.

`plot.py` also works on runs that are still going. Pass `--wandb_project ""` to turn wandb off.

## Setup (as in the paper and the authors' code)

- **Tasks:** task i (i = 1..9) adds two numbers of up to i digits (i random digits each, so uniform on
  [0, 10^i)). The query `"a+b"` is space-padded to 19 characters and reversed; the answer is
  space-padded to 10 characters. 12 characters, one-hot.
- **Student:** encoder LSTM(128) → its last output repeated 10 times → decoder LSTM(128) → linear →
  softmax per answer character. Keras initialization (Glorot input weights, orthogonal recurrent
  weights, forget-gate bias 1). Cross-entropy over all 10 answer positions.
- **Training:** Adam, lr 1e-3, global gradient-norm clipping at 2. Batches of 4,096 freshly generated
  problems; each example's task is drawn from the Teacher's distribution.
- **Teacher timestep ("epoch" in the paper):** 10 batches = 40,960 problems, then the Teacher observes
  per-task accuracy on a fixed validation set of 4,096 problems (uniform over tasks, ~455 per task).
  An answer counts as correct only if all 10 characters are right.
- **Metric:** epochs until accuracy on the whole validation set exceeds 99%; capped at 20,000.
- **Teacher hyperparameters:** epsilon 0.1, tau 0.0004, alpha 0.1, K 10.
- **Baselines:** uniform sampling, and the "combined" manual curriculum of Zaremba & Sutskever (2014)
  (half the current length, half uniform over lengths so far; it moves on when training accuracy
  exceeds 99%).

## Where we differ

- **Paper vs authors' code (we follow the code):** the Window teacher uses the regression slope
  directly as Q (no moving average, i.e. alpha = 1); the Sampling teacher has an `abs` switch.
- **fp16 mixed precision** (autocast + loss scaling): 4.5x faster on the RTX 8000. The authors ran
  fp32. `--amp false` gives fp32.
- **Gate activation:** PyTorch's (cuDNN) LSTM uses the sigmoid; Keras 2.0's default was the hard sigmoid.
- **o_0:** we measure the scores once before training (as in our LLM loop); the authors' code starts
  the previous score at 0. An untrained Student scores 0 on every task, so the two are the same.
- **Validation set:** fixed by `data_seed`, so every run is scored on the same problems.

## Results so far

Runs are still going (3 seeds of the best TSCL teachers from Figure 3 plus the uniform and combined
baselines). Finished so far, epochs until validation accuracy > 99% (the paper's values are read by
eye off its Figure 3, means over 3 seeds):

| Teacher | Paper (approx.) | This reproduction |
| --- | --- | --- |
| Online ε-greedy (abs) | 5,700 | 4,476 (seed 0), 5,686 (seed 1) |
| Online Boltzmann (abs) | 6,300 | 5,991 |
| Window ε-greedy (abs) | 7,000 | 8,187 |
| Window Boltzmann (abs) | 7,100 | 4,507 |
| Sampling (abs) | 6,500 | 8,748 |

At epoch ~8,700, uniform sampling had learned only up to 4-digit numbers, and the combined manual
curriculum up to 6-digit. The paper has uniform not solving within 20,000 epochs.

### Kalman teachers on this task (Dec 18, 2026; `configs/kalman_*.json`)
The Kalman teacher of the LLM experiments (`../pgm_teachers.py`, `LinearGaussianTeacher`, unchanged; the score
variances are binomial, p (1 - p) / (validation problems of the task)). Rounds until validation accuracy > 99%:

| Teacher | seed 0 | seed 1 | seed 2 |
| --- | --- | --- | --- |
| TSCL Online ε-greedy (abs), for comparison | 4,476 | 5,686 | 4,543 |
| Kalman, learnability p (1 - p) of the predicted score (`kalman_learnability`) | 5,166 | 8,069 | 5,436 |
| Kalman, absolute learning progress, the Bayesian version of TSCL Online (`kalman_trend_abs`) | 9,793 | not solved (6 of 9 lengths at round 20,000) | 13,477 |
| Kalman, full transfer matrix, objective = mean accuracy (`kalman_full`) | not solved (6 of 9 lengths) | not solved (7 of 9) | not solved (6 of 9) |

The learnability teacher solves the task in all 3 seeds, which uniform sampling does not do in 20,000 rounds,
but it is not faster than TSCL Online. The other two Kalman teachers fail in some or all seeds within 20,000 rounds. The learnability teacher is in TSCL's range. Thompson sampling from the posterior explores more
than TSCL's ε-greedy rule, which costs rounds here, and the transfer-matrix model has 81 action effects to learn
before it can rank the tasks.

`figures/figure4_<run>.png` is the paper's Figure 4 (task distribution over time) for each finished
run, with the per-task validation accuracy underneath. Every TSCL teacher shows the paper's pattern:
it moves from short to long numbers, one length at a time, and keeps a small share on the lengths
already learned. When the Student forgets a length, the abs teachers move mass back to it (very visible for
Window Boltzmann).
