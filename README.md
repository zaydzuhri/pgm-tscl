# TSCL for LLM finetuning

Teacher-Student Curriculum Learning ([Matiisen et al., 2017](1707.00183v2.pdf)) applied to supervised finetuning of
Qwen3-0.6B-Base on Hendrycks MATH. The **Student** is the LLM. The **tasks** are difficulty buckets of MATH. The
**Teacher** decides what fraction of each training batch comes from each bucket.

Training solutions come from the [DART-Math pool](https://huggingface.co/datasets/hkust-nlp/dart-math-pool-math):
about 1.5M correct solutions (sampled from DeepSeekMath-7B-RL) to the 7.5k MATH train problems, about 200 per problem.
The original 7.5k human-written solutions were too few for SFT: the model overfit after about two epochs. The val split
is held out by problem, so none of its solutions are trained on. DART responses mostly end with `The answer is: X`;
the loader rewrites this as `The answer is $\boxed{X}$.` to match the prompt and the grader. The test set is MATH-500.

The model is a base (pretrained-only) model, which starts at about 32% on MATH-500. The prompt is plain text:
`Problem: <problem>\nPlease reason step by step, and put your final answer within \boxed{}.\nSolution: `.
Training uses standard bf16 mixed precision (fp32 weights and AdamW state, bf16 autocast), the same as HF Trainer's
`bf16=True`. Evals generate with a bf16 copy of the weights.

## Setup and running

```bash
uv sync
uv run train.py --config configs/sft.json            # ordinary finetuning (baseline)
uv run train.py --config configs/tscl_window.json    # TSCL, Window teacher
uv run train.py --config configs/tscl_window.json --seed 1 --teacher_every 20   # CLI flags override the JSON
uv run train.py --config configs/sft.json --subject "Number Theory"            # one MATH subject only (train, val and test)
```

On the Mila cluster, submit through `run_job.sh`, which passes its arguments to `uv run` and keeps the
HuggingFace cache on `$SCRATCH` (SLURM output goes to `slurm_logs/`):

```bash
sbatch run_job.sh train.py --config configs/sft.json
sbatch -J smoke --time=00:30:00 run_job.sh train.py --config configs/smoke.json
```

Runs also log to wandb (project `pgm-tscl`; set `wandb_project`/`wandb_entity`, or `--wandb_project ""` to turn it off).
Log in once with `uv run wandb login`, or put `WANDB_API_KEY` in `.env` (see `.env.example`).

Logs go to `runs/<config>_s<seed>/log.jsonl`, with four record types:
- `train`: loss, LR, the teacher's current distribution (`probs`), and per-bucket data usage
  (`drawn` = total draws, `unique_seen` = distinct examples used, `refills` = times the bucket ran out and started repeating)
- `round` (only for teachers that observe scores): the per-bucket scores and the teacher's Q values
- `val`: loss on the held-out val split, overall and per bucket, every `val_loss_every` steps (and once before training).
  It is the same loss as the training loss and needs no generation, so it is cheap. `--val_loss_every 0` turns it off
- `eval`: every `eval_every` steps, greedy-decoding accuracy on MATH-500 (overall and per level/subject), on the val
  split (per bucket), and on a fixed subset of the training data (`n_train_acc_per_bucket` per bucket, 0 = skip).
  Train accuracy far above val/test accuracy means the model is fitting its training data rather than generalizing

With `save_model` on (it is in every config), the final model is saved once, at the end of training, in bf16 HF format
to `<save_dir>/<run name>` (the configs use `"save_dir": "$SCRATCH/pgm-tscl/models"`; environment variables are
expanded, and an empty `save_dir` means `<out_dir>/model`). Each model is about 1.2 GB. Load it with
`AutoModelForCausalLM.from_pretrained(path)`.

## Files

| file | what it holds | how to extend |
|---|---|---|
| `train.py` | config, model loading, evaluation, the Teacher–Student loop | change `model` in the config |
| `data.py` | dataset → buckets, tokenization, `BucketSampler`, answer checking | add a loader to `DATASETS`, or change `bucket_by` |
| `teachers.py` | all teachers (baselines + the paper's Online / Naive / Window / Sampling) | subclass `Teacher` and add it to `TEACHERS` |

## How TSCL maps onto finetuning

We use the paper's **batch POMDP** (Sec 2.2, Appendix B), which is the formulation for supervised learning:

| paper | here |
|---|---|
| task *i* | a MATH bucket (`bucket_by`: `level` → 5 tasks, `subject` → 7, `level_subject` → 35) |
| action *a_t* | a distribution over buckets; the next `teacher_every` optimizer steps sample batches from it |
| observation *o_t* | per-bucket accuracy (greedy decoding) on held-out MATH train problems (`n_val_per_bucket` per bucket) |
| reward *r_t* | score change *o_t − o_{t−1}* (Online, Sampling) or learning-curve slope (Naive, Window) |
| final task | MATH-500 accuracy (reporting only; the teacher never sees it) |

Training is one ordinary loop over `total_train_steps` optimizer steps. Every `teacher_every` steps is one teacher
timestep: the teacher observes the scores, updates, and picks the distribution for the next `teacher_every` steps.
Baselines (`proportional`, `uniform`) don't observe scores, so for them this costs nothing.

**Cost of the observation**: as in the paper, the score is validation accuracy, which needs generation.
Each teacher timestep generates N × `n_val_per_bucket` answers (160 with the defaults). This is the main
overhead of TSCL over plain finetuning. Use `teacher_every` and `n_val_per_bucket` to trade it off.

## Fair comparison

Ordinary finetuning is just the `proportional` teacher (bucket probability ∝ bucket size, so it matches
shuffled SFT). It therefore runs through exactly the same loop. To compare runs, keep these identical:
`total_train_steps`, `batch_size`, `lr`, `warmup_ratio`, `eval_every`, `data_seed`.
Every run then trains on the same number of examples, uses the same LR schedule, and is evaluated at the same steps.
`teacher_every` only affects teachers that observe scores.

Each log record carries `examples`, `tokens` and `teacher_eval_examples`, so you can plot test accuracy against
training data used. Note that equal steps does not mean equal tokens: Level 5 solutions are longer.

## Teachers (`teacher`, `teacher_kwargs`)

| name | kwargs (defaults) |
|---|---|
| `proportional`, `uniform` | — |
| `online` | `alpha=0.1, policy="greedy"\|"boltzmann", epsilon=0.1, tau=4e-4, use_abs=True` |
| `naive` | same as online + `K=5` (hold one distribution for K rounds) |
| `window` | same as online + `K=10` (FIFO window of scores) |
| `sampling` | `K=10, epsilon=0.1` |

The greedy policy puts 1 - epsilon + epsilon/N of each batch on the task with the largest |Q| (0.92 with the defaults),
and epsilon/N on each other task. Boltzmann (`policy="boltzmann"`) uses p ∝ exp(|Q| / tau) instead. `tau` is on the
scale of Q, i.e. of the score changes. The paper's 4e-4 makes the softmax an argmax for our Q values (~0.01-0.05
for val accuracy every 50 steps). `tau=0.01` gives a soft mix, e.g. Q = (.019, .006, .022, .016, -.003) ->
p = (.28, .08, .38, .20, .06). See `configs/tscl_online_boltzmann.json` and `configs/tscl_window_boltzmann.json`.

## Bayesian (PGM) teachers, full-test evaluation, GRPO, checkpoints

**Kalman-filter teacher** (`teacher: "kalman"`, `pgm_teachers.py`). It keeps a belief over the hidden state of
the POMDP using a linear-Gaussian state-space model (a Gaussian dynamic Bayesian network):

- **Hidden state:** the true per-task scores, a shared trend `m` (how much each task changes in a round whatever
  is trained), and an action-effect matrix `D`, where `D[i, j]` is the extra change of task i when training on task j.
- **Inference:** exact, with a Kalman filter.
- **Learning:** the noise levels are fitted by EM, with a Rauch-Tung-Striebel smoother as the E-step.
- **Action:** chosen by Thompson sampling.

Variants (`teacher_kwargs`):

| kwargs | what the teacher maximizes |
|---|---|
| `dynamics="trend", use_abs=True` | absolute learning progress (TSCL's signal, filtered instead of fitted on a window) |
| `dynamics="full"` (+ `warmup_rounds`) | expected one-step gain of the weighted score `w^T s` (`objective_weights`), through the transfer matrix `D` |
| `dynamics="trend", objective="learnability"` | `p(1-p)` of the predicted success rate (for GRPO: the reward variance) |

`teacher_score: "loss"` makes the teacher observe minus the per-level validation loss instead of generation
accuracy. This is about 40x cheaper (3 s per observation).

**Full MATH test set.** `eval_vllm.py` evaluates saved models with vLLM on all 5,000 MATH test problems, about
±0.7 points instead of ±2.2 for MATH-500. It runs in `$SCRATCH/venvs/vllm_trl`. Submit it with
`sbatch run_eval_vllm.sh results/x.jsonl <model dirs>`.

**SFT experiments**:
- Submit with `sbatch -J name run_train_eval.sh configs/pgm/<config>.json <seed>`. This trains, saves the model
  and appends the full-test result to `results/pgm_eval.jsonl`.
- Summarize with `python research/summarize.py`.
- Plot what a teacher did with `python research/plot_teacher.py runs/pgm/<run> ...`.

**GRPO** (`train_grpo.py`, TRL + vLLM in `$SCRATCH/venvs/vllm_trl`):
- **Setup:** RL finetuning of Qwen3-0.6B-Base (configs `*_base`; the configs without `_base` start from our SFT
  model) on the 7,500 MATH train problems. The reward is 1 for a correct boxed answer, else 0. Each step uses
  32 problems × 8 sampled answers, lr 1e-6.
- **What the teacher controls and sees:** it chooses the problems of each step, either through a mixture over
  buckets (levels) or problem by problem (`teacher_unit: "problem"`). It observes the success rates of the
  sampled answers, which come at no extra cost.
- **Teachers** (`teachers.py`, `pgm_teachers.py`):

  | teacher | unit | idea |
  |---|---|---|
  | `kalman` with `objective="learnability"` | levels | Kalman-filtered success rates, prefer p(1-p) |
  | `problem_kalman` | problems | hierarchical linear-Gaussian regression from problem features, prefer p(1-p) |
  | `problem_kalman` with `action="allocate"` | problems | random problems; the teacher splits the answers among them (Knapsack RL) |
  | `problem_beta` | problems | per-problem Beta posteriors (MoPPS-like) |
  | `sec` | levels | SEC: Boltzmann bandit rewarded by the mean absolute advantage |
  | `gradient_transfer` | levels | Kalman-filtered sketches of each level's gradient; prefer levels whose gradient best matches the whole training set's |

- **Running:** submit with `sbatch -J name run_grpo.sh configs/grpo/<config>.json <seed>`, adding
  `--snapshot_every 50` for accuracy-vs-step curves. Results go to `results/grpo_eval.jsonl`, and wandb project
  `pgm-tscl-grpo`. Plot with `python research/plot_curves.py --configs ... --start_model Qwen3-0.6B-Base`.
  The running log of results is `research/notes.md`.

**Checkpoints and preemption.** Both training scripts save a checkpoint to `$SCRATCH/pgm-tscl/checkpoints/<run>`
(`checkpoint_every`: 200 SFT steps or 25 GRPO steps).
- **Resuming:** a run that finds its checkpoint resumes from it. That covers the model, optimizer, LR schedule,
  teacher, sampler and random states. For SFT this repeats the interrupted steps exactly. For GRPO the answers
  sampled by vLLM after resuming differ, because vLLM's random state is not saved. The log is cut back to the
  checkpoint's step, and the same wandb run continues. wandb ignores the repeated steps and keeps the values it
  logged before the interruption.
- **Names:** GRPO models and checkpoints are named `grpo_<config>_s<seed>`, to keep them apart from SFT runs
  with the same config name.
- **Finishing:** a finished run writes `runs/.../finished` and deletes its checkpoint.
- **What the job scripts do:**
  - They skip training for finished runs.
  - They retry a failed start up to 5 times.
  - Venvs on `$SCRATCH` must be installed with `UV_LINK_MODE=copy`. Otherwise their files are hard links to
    uv's cache, and on the BeeGFS scratch filesystem reading hard-linked files often fails with "No such file
    or directory" (in a test, 13 of 24 parallel imports failed, and 0 of 24 with a copied venv).
  - Evaluation skips models already in the results file.

  So a preempted and requeued job just continues.
