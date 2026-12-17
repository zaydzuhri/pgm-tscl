# TSCL for LLM Finetuning: Progress Report

As of 2026-12-02

## Goal and setup

We apply Teacher-Student Curriculum Learning (Matiisen et al., 2017) to supervised finetuning (SFT) of a small LLM on competition math, and compare it against plain SFT at an equal training budget.

- **Student:** Qwen3-0.6B-Base (pretrained only, no instruction tuning). Plain-text prompt: `Problem: ... Please reason step by step, and put your final answer within \boxed{}. Solution:`
- **Tasks:** the 5 difficulty levels of Hendrycks MATH (optionally by subject, or one subject only).
- **Teacher (batch POMDP formulation):** every `teacher_every` steps it observes per-level greedy accuracy on a held-out val split (32 problems per level) and picks the distribution over levels for the next batches.
- **Teachers implemented:** Online, Naive, Window, Sampling (paper's Algorithms 5-8), with epsilon-greedy or Boltzmann (softmax) policies. Baselines: proportional (= ordinary shuffled SFT) and uniform.
- **Fair comparison:** every run uses the same steps, batch size (32), LR schedule, eval steps and data split; only the mix of levels per batch differs. Logs also count examples, tokens and the teacher's extra generations.
- **Evaluation:** MATH-500 accuracy (greedy decoding, final `\boxed{}` answer, symbolic equivalence check) every 200 steps, plus val/train accuracy and val loss.
- **Code:** 3 Python files (`train.py`, `data.py`, `teachers.py`), one JSON config per run with CLI overrides, wandb logging. Runs on the Mila cluster (1x A100 80GB per run) through a generic SLURM wrapper, with the HF cache on scratch storage.

## Development timeline

A first local session (Nov 6-8) built the minimal repo and a handoff file. All later work below was done on the Mila cluster.

| Date | Change | Why |
| --- | --- | --- |
| Nov 6-8 | Minimal repo: teachers, bucket sampler, MATH loader, answer checker, configs | Initial implementation from the paper |
| Nov 9 | SLURM wrapper, wandb logging, unbuffered logs, gradient checkpointing, bf16 generation copy for evals | Get runs working on the cluster at a usable speed |
| Nov 9 | Base model instead of instruct; standard bf16 mixed precision (fp32 master weights) | SFT on MATH degraded the instruct model; pure bf16 left 90% of weights unchanged |
| Nov 9 | Nested teacher/student loop replaced by one ordinary training loop (teacher acts every `teacher_every` steps) | Simpler, and plain SFT no longer runs any teacher evals |
| Nov 10 | Train / val / test accuracy at every eval; per-level val loss every 50 steps | Tell under-fitting, overfitting and noise apart |
| Nov 11 | Training data switched to the DART-Math pool (1.55M solutions to the same MATH train problems) | 7.5k human solutions were too few: SFT overfit and never beat the base model |
| Nov 11 | Boltzmann (softmax) teacher configs with a temperature fitted to our score scale | The default epsilon-greedy put 92% of every batch on one level |
| Nov 14 | Optional `subject` filter (from Yanis' branch, merged with fixes); final models saved in bf16 to scratch storage | Single-subject experiments; keep trained models |

## Issues and how we solved them

| Issue | Cause | Fix |
| --- | --- | --- |
| SFT made the model worse (MATH-500 27% to 17-24%) | Only 7.5k human solutions: held-out loss bottomed near 1.7 epochs then rose (0.66 to 1.27); terse human solutions also changed the model's answer style | Switched to the DART-Math pool, ~200 correct solutions per problem; a 3,000-step run never repeats a solution |
| Loss not decreasing, weights barely moving | Pure bf16 AdamW at lr 1e-5: updates rounded away, 90% of weights unchanged | Standard mixed precision (fp32 weights and optimizer, bf16 autocast) |
| Instruct model degraded 51% to 21% | SFT on human solutions fights the instruct model's post-training | Base model only (no chat template); instruct models would need RL |
| Base model scored 0.6% with the chat template | Untrained chat tokens | Plain-text prompt: 32% on MATH-500 at start |
| Out of memory; 28-min evals | 2,048-token sequences; fp32 generation | Gradient checkpointing, 80 GB A100, bf16 copy for generation (1.7x faster) |
| Teacher distribution looked erratic | Epsilon-greedy puts 92% on one level; scores on 32 problems per level are noisy (about ±12% per change) | Boltzmann policy with tau = 0.01; open question on less noisy scores |
| DART answers not gradable | 81% end in "The answer is: X" with no `\boxed{}` | Loader rewrites the ending as `\boxed{X}`; 96.9% of rewritten solutions grade correct |
| 6,000-step runs never finished | Jobs on the preemptible partition were preempted, and training restarts from scratch | Open: checkpoint/resume, or a non-preemptible partition |

We ruled out bugs in masking, padding, the loss and optimisation with a dedicated diagnostic (loss matches HF exactly; one batch overfits to ~0.001).

## Results so far

With the DART-Math data, SFT now works: every run climbs from 27% to 37-42% on MATH-500, but no teacher clearly beats plain SFT yet.

MATH-500 accuracy after 3,000 steps (all subjects, lr 2e-5, teacher_every 50, seed 0; base model before training: 27.2%; one eval varies by about ±2 points). The full curves are a chart in the online doc / wandb.

| Run | Final accuracy (step 3,000) |
| --- | --- |
| Online, greedy | 41.8% |
| Online, Boltzmann | 41.8% |
| Plain SFT | 41.6% |
| Sampling | 40.8% |
| Window, Boltzmann | 40.4% |
| Window, greedy | 36.6% |

- Earlier SFT on the 7.5k human solutions went the other way: 27.2% to 17.2% after 1,500 steps.
- The best teachers (Online, 41.8%) are within one eval's noise of plain SFT (41.6%); Window with greedy is lowest (36.6%).
- Every run dips after step 200, as the learning rate reaches its peak, then recovers.
- By step 3,000 train accuracy (~65%) is ahead of val accuracy (~48-54%), a mild generalization gap.
- The greedy teachers put ~92% of each 50-step window on one level, picked from noisy score changes.

| Other experiment | Plain SFT | TSCL | Note |
| --- | --- | --- | --- |
| Lower LR (1e-5, 20% warmup) | 43.4% | 41.4% (Online, Boltzmann) | Window run stopped at step 200 |
| Algebra only (124 test problems; base 42.7%) | 54.8%, peak 61.3% | 58.1%, peak 64.5% (Window, Boltzmann) | Single-subject test set is noisier (±4 points) |
| 6,000 steps | none | none | Preempted at 2,280-3,200 steps |

## Status and next steps

The pipeline is complete and SFT now works; the open question is whether any teacher beats plain SFT beyond noise.

- [ ] Repeat the main comparison over 2-3 seeds: one MATH-500 eval varies by about ±2 points, as large as the gaps between teachers.
- [ ] Add checkpoint/resume so long runs survive preemption.
- [ ] More hyperparameter tuning (learning rate, warmup, `teacher_every`, the teachers' epsilon and tau).
- [ ] Fully reproduce the TSCL paper's main result (an LSTM learning decimal addition) to check that our teachers work as in the paper.
