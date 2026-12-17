"""TSCL for RL finetuning: GRPO on MATH, with a Teacher choosing the difficulty level of each batch of problems.

Same batch POMDP as train.py, with RL instead of SFT:
  action      a_t : a distribution over the N task buckets (MATH levels); the problems of the next
                    `teacher_every` GRPO steps are drawn from it.
  observation o_t : per-bucket success rate of the Student's own sampled answers during those steps. It comes for
                    free with GRPO (every problem is answered num_generations times and graded), so the Teacher
                    needs no separate evaluation. New problems every round, so the sampling noise is binomial
                    and independent between rounds: variance p(1-p)/n, passed to the Kalman teachers.
  Buckets that got no problems in a round are unobserved (NaN).

GRPO (Shao et al. 2024) samples num_generations answers per problem and uses the group's mean reward as the
baseline (advantage = reward - group mean), so no value network is needed. The reward is 1 for a correct final
\\boxed{} answer, else 0. Problems that are always or never solved give zero advantage, so which problems are
chosen matters much more than in SFT. Training uses TRL's GRPOTrainer, with generation by vLLM on the same GPU.

Runs in the TRL + vLLM environment ($SCRATCH/venvs/grpo), see run_grpo.sh:
    $SCRATCH/venvs/grpo/bin/python train_grpo.py --config configs/grpo/uniform.json --seed 0
"""
import argparse
import dataclasses
import glob
import json
import math
import os
import pickle
import shutil
import time
from dataclasses import dataclass, field

import numpy as np
import torch
from datasets import Dataset, load_dataset
from torch.utils.data import Sampler
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback

import data
import teachers

MATH_SUBJECTS = {"algebra": "Algebra", "counting_and_probability": "Counting & Probability", "geometry": "Geometry",
                 "intermediate_algebra": "Intermediate Algebra", "number_theory": "Number Theory",
                 "prealgebra": "Prealgebra", "precalculus": "Precalculus"}


@dataclass
class Config:
    # --- Student and tasks ---
    model: str = "$SCRATCH/pgm-tscl/models/sft_qwen_dart_math_3000_lr1e5_wu02"   # our SFT model (from the base model)
    bucket_by: str = "level"            # level | subject | level_subject
    teacher_unit: str = "bucket"        # "bucket": the teacher's tasks are the buckets; "problem": every problem is a
                                        # task (e.g. teacher "problem_kalman"); buckets are then only used for logging
    # --- Teacher ---
    teacher: str = "proportional"       # teachers.TEACHERS; "proportional" = ordinary GRPO (random problems)
    teacher_kwargs: dict = field(default_factory=dict)
    teacher_every: int = 2              # GRPO steps per Teacher round
    # Hints (as in QuestA, arXiv 2507.13266): a task is a bucket x hint ratio h, whose prompt ends with the first
    # fraction h of the problem's reference solution (cut before its final answer). [0.0] = no hints. Test prompts
    # never have hints.
    hint_ratios: list = field(default_factory=lambda: [0.0])
    # Answer allocation (teacher "problem_kalman" with teacher_kwargs action="allocate"): random problems, and the
    # teacher splits the problems_per_step x num_generations answers among them, in units of allocation_unit
    # answers, each problem getting between allocation_min_answers and allocation_max_answers.
    allocation_unit: int = 2
    allocation_min_answers: int = 2
    allocation_max_answers: int = 64
    # Gradient sketches (teachers with uses_gradients, e.g. "gradient_transfer"): for every answer, a random projection
    # R_out G R_in^T (gradient_sketch_dims^2 numbers) of its gradient G of one layer's MLP output projection
    # (decoder layer gradient_sketch_layer). Inner products of sketches approximate inner products of gradients.
    gradient_sketch_layer: int = -1
    gradient_sketch_dims: int = 32
    # --- GRPO ---
    total_train_steps: int = 150        # optimizer steps (one generation batch each)
    problems_per_step: int = 32
    num_generations: int = 8            # answers sampled per problem (the GRPO group)
    micro_batch_size: int = 16          # answers per forward/backward pass (memory)
    lr: float = 1e-6
    warmup_ratio: float = 0.0
    beta: float = 0.0                   # KL penalty to the reference model (0 = none, the current common choice)
    temperature: float = 1.0
    max_completion_length: int = 1024
    vllm_gpu_memory_utilization: float = 0.3
    # --- Logging ---
    seed: int = 0
    out_dir: str = ""                   # default: runs/grpo/<config name>_s<seed>
    save_dir: str = "$SCRATCH/pgm-tscl/models"
    snapshot_every: int = 0             # also save the model every this many steps to <save_dir>/<run name>_step<k>, to
                                        # evaluate test accuracy during training (0 = only the final model)
    checkpoint_every: int = 25          # GRPO steps between checkpoints (0 = never). A run that finds its checkpoint resumes from it
    checkpoint_dir: str = "$SCRATCH/pgm-tscl/checkpoints"   # checkpoints go to <checkpoint_dir>/<run name> (about 7 GB each)
    wandb_project: str = "pgm-tscl-grpo"


def load_config():
    """Dataclass defaults, then the --config JSON file, then --key value CLI flags (same as train.py)."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    for config_field in dataclasses.fields(Config):
        parse_type = {bool: lambda text: text.lower() in ("1", "true", "yes"), dict: json.loads}.get(config_field.type, config_field.type)
        parser.add_argument(f"--{config_field.name}", type=parse_type, default=None)
    cli_args = vars(parser.parse_args())
    config_path = cli_args.pop("config")
    values = json.load(open(config_path)) if config_path else {}
    values.update({key: value for key, value in cli_args.items() if value is not None})
    config = Config(**values)
    if not config.out_dir:
        run_name = os.path.splitext(os.path.basename(config_path))[0] if config_path else config.teacher
        config.out_dir = os.path.join("runs", "grpo", f"{run_name}_s{config.seed}")
    return config


def solution_hint(solution, ratio):
    """The first `ratio` of the reference solution's text before its last \\boxed{...} sentence, cut at a space."""
    if ratio <= 0:
        return ""
    box_start = max(solution.rfind("\\boxed"), solution.rfind("\\fbox"))
    before_answer = solution[:box_start] if box_start >= 0 else solution
    sentence_end = max(before_answer.rfind(". "), before_answer.rfind(".\n"), before_answer.rfind("$$"))
    if sentence_end > 0:                         # drop the sentence that states the answer
        before_answer = before_answer[:sentence_end + 1]
    cut = before_answer.rfind(" ", 0, int(ratio * len(before_answer)) + 1)
    return before_answer[:cut].rstrip() + " " if cut > 0 else ""


def load_math_train(bucket_by, hint_ratios=(0.0,)):
    """The 7,500 MATH train problems with their reference answers (last \\boxed{} of the solution), grouped into
    buckets. With several hint ratios, every problem appears once per ratio (bucket "<bucket>|hint<ratio>").
    Returns the rows and the bucket names."""
    rows = []
    for config_name, subject in MATH_SUBJECTS.items():
        for row in load_dataset("EleutherAI/hendrycks_math", config_name, split="train"):
            answer = data.last_boxed(row["solution"])
            level = row["level"].removeprefix("Level ").strip()
            if answer is None or not level.isdigit():
                continue
            rows.append(dict(problem=row["problem"], answer=answer, level=int(level), subject=subject,
                             solution=row["solution"]))
    for problem_index, row in enumerate(rows):
        row["problem_index"] = problem_index   # position in the 7,500 train problems (for problems.jsonl)
    if len(hint_ratios) > 1 or hint_ratios[0] > 0:
        rows = [dict(row, hint=ratio) for ratio in hint_ratios for row in rows]
        key = lambda row: f"{data.bucket_key(row, bucket_by)}|hint{row['hint']:.2f}"
    else:
        rows = [dict(row, hint=0.0) for row in rows]
        key = lambda row: data.bucket_key(row, bucket_by)
    names = sorted({key(row) for row in rows})
    for row_index, row in enumerate(rows):
        row["row_index"] = row_index           # the dataset row (= problem_index without hints)
        row["bucket"] = names.index(key(row))
        row["prompt"] = data.format_prompt(row["problem"]) + solution_hint(row.pop("solution"), row["hint"])
    return rows, names


class TeacherState:
    """Shared between the sampler (reads the current action), the reward function (records outcomes) and the
    teacher callback (turns outcomes into an observation and updates the action)."""

    def __init__(self, probs, num_tasks, num_buckets):
        self.probs = np.asarray(probs, dtype=np.float64)          # (N,) the current action a_t
        self.successes = np.zeros(num_tasks)                       # (N,) correct answers this round
        self.counts = np.zeros(num_tasks)                          # (N,) answers this round
        self.bucket_successes = np.zeros(num_buckets)              # (B,) the same per bucket, for logging
        self.bucket_counts = np.zeros(num_buckets)                 # (B,) (B = N unless teacher_unit="problem")
        self.log_length_sums = np.zeros(num_tasks)                 # (N,) sum of log answer lengths (tokens) this round
        self.abs_advantage_sums = np.zeros(num_tasks)              # (N,) sum over this round's problems of the mean
        self.abs_advantage_problems = np.zeros(num_tasks)          # (N,) |advantage| of their answers, and their number
        self.problem_sketches = {}                                  # problem index -> (dims^2,) gradient sketch this round


class TeacherSampler(Sampler):
    """Replaces TRL's RepeatSampler: same output layout (each problem index repeated num_generations times, each
    generation batch repeated repeat_count times), but the problems of each generation batch are drawn from the
    buckets according to the Teacher's current action. Each bucket is a shuffled queue (no repeats until it is
    used up), like data.BucketSampler. The sampler is read lazily, so a new action applies from the next
    generation batch on."""

    def __init__(self, buckets, teacher_state, mini_repeat_count, batch_size, repeat_count, seed, per_problem=False,
                 allocate=None, problems_per_step=0):
        self.buckets = buckets                       # N lists of dataset indices
        self.per_problem = per_problem               # True: the action is a distribution over problems
        self.allocate = allocate                     # if set: problems -> answers per problem (answer allocation)
        self.problems_per_step = problems_per_step   # random problems per generation batch, for answer allocation
        self.problem_queue = []                      # all problems, shuffled (answer allocation)
        self.teacher_state = teacher_state
        self.mini_repeat_count = mini_repeat_count
        self.batch_size = batch_size                 # distinct problems per generation batch
        self.repeat_count = repeat_count
        self.random_generator = np.random.default_rng(seed)
        self.queues = [[] for _ in buckets]

    def get_state(self):
        return {"random_generator": self.random_generator, "queues": self.queues, "problem_queue": self.problem_queue}

    def set_state(self, state):
        self.random_generator, self.queues = state["random_generator"], state["queues"]
        self.problem_queue = state.get("problem_queue", [])

    def _next_problem(self, bucket):
        if not self.queues[bucket]:
            self.queues[bucket] = self.random_generator.permutation(self.buckets[bucket]).tolist()
        return self.queues[bucket].pop()

    def _next_random_problem(self):
        if not self.problem_queue:
            self.problem_queue = self.random_generator.permutation(sum(len(bucket) for bucket in self.buckets)).tolist()
        return self.problem_queue.pop()

    def __iter__(self):
        while True:
            probs = self.teacher_state.probs
            if self.allocate is not None:   # random problems; each gets answers // mini_repeat_count units
                problems = [self._next_random_problem() for _ in range(self.problems_per_step)]
                answers = self.allocate(problems)                                   # (problems_per_step,)
                chunk = [problem for problem, count in zip(problems, answers) for _ in range(count // self.mini_repeat_count)]
                assert len(chunk) == self.batch_size, (len(chunk), self.batch_size)
            elif self.per_problem:   # batch_size distinct problems, drawn according to the action
                chunk = self.random_generator.choice(len(probs), self.batch_size, replace=False, p=probs / probs.sum()).tolist()
            else:
                counts = self.random_generator.multinomial(self.batch_size, probs / probs.sum())   # (N,) problems per bucket
                chunk = [self._next_problem(bucket) for bucket, count in enumerate(counts) for _ in range(count)]
            self.random_generator.shuffle(chunk)
            for _ in range(self.repeat_count):
                for index in chunk:
                    for _ in range(self.mini_repeat_count):
                        yield int(index)

    def __len__(self):
        return 10 ** 9   # endless; training length is set by max_steps


def find_checkpoint(checkpoint_folder):
    """The newest complete checkpoint (HF's checkpoint-<step> folder with our teacher_state.pkl, which is written
    last), or None."""
    candidates = [folder for folder in glob.glob(os.path.join(checkpoint_folder, "checkpoint-*"))
                  if os.path.exists(os.path.join(folder, "teacher_state.pkl"))]
    return max(candidates, key=lambda folder: int(folder.rsplit("-", 1)[1])) if candidates else None


def main():
    config = load_config()
    os.makedirs(config.out_dir, exist_ok=True)
    # "grpo_" keeps the model and checkpoint folders apart from SFT runs of the same name (e.g. uniform_s0).
    run_name = "grpo_" + os.path.basename(os.path.normpath(config.out_dir))
    model_path = os.path.join(os.path.expandvars(config.save_dir), run_name)
    checkpoint_folder = os.path.join(os.path.expandvars(config.checkpoint_dir), run_name)
    json.dump(dataclasses.asdict(config), open(os.path.join(config.out_dir, "config.json"), "w"), indent=2)
    # Resume from this run's newest checkpoint if there is one (e.g. the job was preempted and requeued).
    resume_from = find_checkpoint(checkpoint_folder) if config.checkpoint_every else None
    resume_state = None
    log_path = os.path.join(config.out_dir, "log.jsonl")
    # Per-problem outcomes: one record per generation batch, with the problems drawn and their correct answers.
    problems_path = os.path.join(config.out_dir, "problems.jsonl")
    if resume_from:
        with open(os.path.join(resume_from, "teacher_state.pkl"), "rb") as state_file:
            resume_state = pickle.load(state_file)
        # Keep the logs up to the checkpoint; the steps after it are about to be redone.
        for path in (log_path, problems_path):
            kept = [line for line in open(path) if json.loads(line).get("step", 0) <= resume_state["step"]] if os.path.exists(path) else []
            with open(path, "w") as rewritten:
                rewritten.writelines(kept)
        log_file, problems_file = open(log_path, "a"), open(problems_path, "a")
        print(f"resuming from {resume_from} at step {resume_state['step']}")
    else:
        shutil.rmtree(checkpoint_folder, ignore_errors=True)   # leftovers of an older run with the same name
        log_file, problems_file = open(log_path, "w"), open(problems_path, "w")
    if config.wandb_project:
        os.environ["WANDB_PROJECT"] = config.wandb_project
        # A resumed run continues the same wandb run (HF's wandb callback reads these variables).
        os.environ["WANDB_RUN_ID"] = resume_state["wandb_id"] if resume_state else os.urandom(4).hex()
        os.environ["WANDB_RESUME"] = "allow"

    from trl import GRPOConfig, GRPOTrainer   # imported here so --help works without loading TRL

    rows, names = load_math_train(config.bucket_by, config.hint_ratios)
    assert config.teacher_unit in ("bucket", "problem")
    per_problem = config.teacher_unit == "problem"
    hints = len(config.hint_ratios) > 1 or config.hint_ratios[0] > 0
    assert not (per_problem and hints), "hints are tasks of a bucket teacher"
    dataset = Dataset.from_list(rows)
    buckets = [[index for index, row in enumerate(rows) if row["bucket"] == task_id] for task_id in range(len(names))]
    bucket_sizes = [len(bucket) for bucket in buckets]
    row_buckets = np.array([row["bucket"] for row in rows])                                   # (number of problems,)
    num_tasks = len(rows) if per_problem else len(names)
    print(f"buckets={dict(zip(names, bucket_sizes))}, teacher tasks: {num_tasks}")

    if resume_state is not None:   # the Teacher (its whole belief / history) and the current round's tallies
        teacher, teacher_state = resume_state["teacher"], resume_state["teacher_state"]
        previous_scores, teacher_round = resume_state["previous_scores"], resume_state["teacher_round"]
        if not hasattr(teacher_state, "bucket_counts"):   # checkpoint of an older version (bucket teachers only)
            teacher_state.bucket_successes, teacher_state.bucket_counts = teacher_state.successes.copy(), teacher_state.counts.copy()
        if not hasattr(teacher_state, "abs_advantage_sums"):   # checkpoint of an older version
            teacher_state.abs_advantage_sums, teacher_state.abs_advantage_problems = np.zeros(num_tasks), np.zeros(num_tasks)
        if not hasattr(teacher_state, "log_length_sums"):   # checkpoint of an older version
            teacher_state.log_length_sums = np.zeros(len(teacher_state.counts))
        if not hasattr(teacher_state, "problem_sketches"):
            teacher_state.problem_sketches = {}
    else:
        teacher = teachers.make_teacher(config.teacher, num_tasks, [1] * num_tasks if per_problem else bucket_sizes,
                                        seed=config.seed, **config.teacher_kwargs)
        teacher_state = TeacherState(teacher.distribution(), num_tasks, len(names))
        previous_scores = np.full(num_tasks, np.nan)   # for teachers that cannot handle unobserved buckets
        teacher_round = 0
    samplers = []   # the TeacherSampler the trainer creates (its state is saved with each checkpoint)
    allocating = getattr(teacher, "action", "select") == "allocate"
    assert not allocating or per_problem, "answer allocation needs teacher_unit='problem'"
    # TRL's group size: with answer allocation a problem gets several groups of allocation_unit answers, and the
    # advantages are then computed over all of a problem's answers (Trainer._generate_and_score_completions).
    trl_num_generations = config.allocation_unit if allocating else config.num_generations
    last_scored = {}   # rewards and problems of the latest generation batch, in TRL's order
    uses_gradients = getattr(teacher, "uses_gradients", False)
    sketch_parts = []      # (forward order, (rows, dims^2) sketches) from the gradient hooks of the current micro-batch
    micro_batch = {}       # problem index of every row of the current micro-batch

    def correctness_reward(prompts, completions, answer, bucket, problem_index, row_index, hint, completion_ids, **unused):
        """1.0 if the completion's last \\boxed{} matches the reference answer, else 0.0. Also records the
        outcome per bucket (the Teacher's observation) and per problem (problems.jsonl). Answers are grouped by
        dataset row (a problem with a given hint), which is the problem when there are no hints."""
        rewards = [1.0 if data.is_correct(completion, reference) else 0.0 for completion, reference in zip(completions, answer)]
        for task_id, index, reward, ids in zip(bucket, row_index, rewards, completion_ids):
            teacher_state.successes[index if per_problem else task_id] += reward
            teacher_state.counts[index if per_problem else task_id] += 1
            teacher_state.log_length_sums[index if per_problem else task_id] += math.log(max(len(ids), 1))
            teacher_state.bucket_successes[task_id] += reward
            teacher_state.bucket_counts[task_id] += 1
        correct, count = {}, {}
        for index, reward in zip(row_index, rewards):
            correct[index] = correct.get(index, 0) + int(reward)
            count[index] = count.get(index, 0) + 1
        last_scored.update(rewards=rewards, row_index=list(row_index))
        # Mean |advantage| of each problem's answers (SEC's reward), with GRPO's advantage
        # (r - mean) / (std + 1e-4) over the problem's answers, std with Bessel's correction as in TRL:
        # for k correct of n, p = k / n, it is 2 p (1 - p) / (sqrt(p (1 - p) n / (n - 1)) + 1e-4).
        for index in count:
            n, success = count[index], correct[index] / count[index]
            mean_abs_advantage = 2 * success * (1 - success) / (math.sqrt(success * (1 - success) * n / max(n - 1, 1)) + 1e-4)
            task_id = index if per_problem else row_buckets[index]
            teacher_state.abs_advantage_sums[task_id] += mean_abs_advantage
            teacher_state.abs_advantage_problems[task_id] += 1
        # Fraction of problems whose answers all got the same reward (no gradient). Same as TRL's
        # frac_reward_zero_std, except with answer allocation, where TRL's groups are parts of a problem's answers.
        trainer._metrics["train"]["frac_problem_zero_std"].append(
            float(np.mean([correct[index] in (0, count[index]) for index in count])))
        # These answers train the next optimizer step, hence global_step + 1.
        record = dict(step=trainer.state.global_step + 1, index=[rows[index]["problem_index"] for index in count],
                      correct=[correct[index] for index in count], count=[count[index] for index in count])
        if hints:
            record["hint"] = [rows[index]["hint"] for index in count]
        problems_file.write(json.dumps(record) + "\n")
        problems_file.flush()
        return rewards

    def log(record):
        log_file.write(json.dumps(record) + "\n")
        log_file.flush()

    class SnapshotCallback(TrainerCallback):
        """Saves the model every `snapshot_every` steps (in fp32, as trained), for accuracy-vs-step curves."""

        def on_step_end(self, args, state, control, **kwargs):
            step = state.global_step
            if config.snapshot_every and step % config.snapshot_every == 0 and step < config.total_train_steps:
                snapshot_path = f"{model_path}_step{step}"
                if not os.path.exists(os.path.join(snapshot_path, "config.json")):   # already saved before a resume
                    trainer.save_model(snapshot_path)
                    print(f"saved a snapshot at step {step} to {snapshot_path}")

    class TeacherCallback(TrainerCallback):
        """One Teacher timestep every teacher_every steps: observe o_t (per-bucket success rates of this round's
        answers), update the Teacher, choose the action a_t for the next round."""

        def on_step_end(self, args, state, control, **kwargs):
            nonlocal teacher_round, previous_scores
            if state.global_step % config.teacher_every != 0:
                return
            teacher_round += 1
            counts = teacher_state.counts.copy()
            scores = np.where(counts > 0, teacher_state.successes / np.maximum(counts, 1), np.nan)          # (N,)
            clipped = np.clip(np.nan_to_num(scores, nan=0.5), 0.05, 0.95)
            score_variances = clipped * (1 - clipped) / np.maximum(counts, 1)                                # (N,) binomial
            log_lengths = np.where(counts > 0, teacher_state.log_length_sums / np.maximum(counts, 1), np.nan)   # (N,)
            teacher_state.log_length_sums[:] = 0
            bucket_counts = teacher_state.bucket_counts.copy()                                                # (B,)
            bucket_scores = np.where(bucket_counts > 0, teacher_state.bucket_successes / np.maximum(bucket_counts, 1), np.nan)
            for tally in (teacher_state.successes, teacher_state.counts, teacher_state.bucket_successes, teacher_state.bucket_counts):
                tally[:] = 0
            abs_advantage_problems = teacher_state.abs_advantage_problems.copy()                              # (N,)
            abs_advantages = np.where(abs_advantage_problems > 0, teacher_state.abs_advantage_sums / np.maximum(abs_advantage_problems, 1), np.nan)
            teacher_state.abs_advantage_sums[:] = 0
            teacher_state.abs_advantage_problems[:] = 0
            if uses_gradients:
                teacher.update_gradients(teacher_state.problem_sketches, row_buckets)
                teacher_state.problem_sketches = {}
            if getattr(teacher, "uses_abs_advantages", False):   # SEC
                teacher.update(abs_advantages)
            elif getattr(teacher, "uses_counts", False):   # e.g. per-problem Beta posteriors
                teacher.update(scores, counts=counts)
            elif getattr(teacher, "uses_lengths", False):   # cost-aware per-problem Kalman
                teacher.update(scores, score_variances=score_variances, log_lengths=log_lengths, answer_counts=counts)
            elif getattr(teacher, "uses_score_variances", False):
                teacher.update(scores, score_variances=score_variances)
            elif teacher.needs_scores:
                # TSCL teachers need every score: an unobserved bucket keeps its last score (reward 0).
                filled = np.where(np.isnan(scores), previous_scores, scores)
                filled = np.where(np.isnan(filled), np.nanmean(scores), filled)
                teacher.update(filled)
                previous_scores = filled
            teacher_state.probs = np.asarray(teacher.distribution(), dtype=np.float64)
            # Logged per bucket (for a per-problem teacher: the bucket's total probability).
            bucket_probs = np.bincount(row_buckets, weights=teacher_state.probs, minlength=len(names)) if per_problem else teacher_state.probs
            record = dict(type="round", round=teacher_round, step=state.global_step, names=names,
                          scores=[None if np.isnan(score) else float(score) for score in bucket_scores],
                          counts=bucket_counts.tolist(), probs=bucket_probs.tolist(), **teacher.state())
            log(record)
            print(f"[teacher] round {teacher_round} step {state.global_step} scores={np.round(bucket_scores, 3).tolist()} "
                  f"counts={bucket_counts.astype(int).tolist()} next probs={np.round(bucket_probs, 3).tolist()}")
            if config.wandb_project:
                import wandb
                if wandb.run is not None:
                    metrics = {f"teacher/probs/{name}": float(p) for name, p in zip(names, bucket_probs)}
                    metrics.update({f"teacher/scores/{name}": float(s) for name, s in zip(names, bucket_scores) if not np.isnan(s)})
                    wandb.log(metrics, commit=False)

    class CheckpointCallback(TrainerCallback):
        """HF's checkpoint (model, optimizer, LR schedule, random states, step) gets our state added: the
        Teacher, the round's tallies and the sampler. Written last, so its presence marks a complete checkpoint."""

        def on_save(self, args, state, control, **kwargs):
            folder = os.path.join(args.output_dir, f"checkpoint-{state.global_step}")
            with open(os.path.join(folder, "teacher_state.pkl.tmp"), "wb") as state_file:
                pickle.dump(dict(step=state.global_step, teacher=teacher, teacher_state=teacher_state,
                                 previous_scores=previous_scores, teacher_round=teacher_round,
                                 sampler=samplers[-1].get_state() if samplers else None,
                                 wandb_id=os.environ.get("WANDB_RUN_ID")), state_file)
            os.rename(os.path.join(folder, "teacher_state.pkl.tmp"), os.path.join(folder, "teacher_state.pkl"))
            print(f"saved a checkpoint at step {state.global_step} to {folder}")

    def allocate(problems):
        return teacher.allocate(problems, config.problems_per_step * config.num_generations, config.allocation_unit,
                                config.allocation_min_answers, config.allocation_max_answers)

    class Trainer(GRPOTrainer):
        def _get_train_sampler(self, dataset=None):
            sampler = TeacherSampler(buckets, teacher_state, mini_repeat_count=self.num_generations,
                                     batch_size=self.args.generation_batch_size // self.num_generations,
                                     repeat_count=self.num_iterations * self.args.steps_per_generation, seed=config.seed,
                                     per_problem=per_problem, allocate=allocate if allocating else None,
                                     problems_per_step=config.problems_per_step)
            if resume_state is not None and resume_state["sampler"] is not None:
                sampler.set_state(resume_state["sampler"])
            samplers.append(sampler)
            return sampler

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            micro_batch["row_index"] = inputs["row_index"].tolist()
            return super().compute_loss(model, inputs, return_outputs, num_items_in_batch)

        def training_step(self, model, inputs, num_items_in_batch):
            sketch_parts.clear()
            loss = super().training_step(model, inputs, num_items_in_batch)
            if uses_gradients:   # the backward pass is done: add each answer's sketch to its problem's
                sketches = torch.cat([part for _, part in sorted(sketch_parts, key=lambda item: item[0])]).cpu().numpy()
                assert len(sketches) == len(micro_batch["row_index"]), (len(sketches), len(micro_batch["row_index"]))
                for problem, sketch in zip(micro_batch["row_index"], sketches):
                    teacher_state.problem_sketches[problem] = teacher_state.problem_sketches.get(problem, 0) + sketch
            return loss

        def _generate_and_score_completions(self, inputs):
            output = super()._generate_and_score_completions(inputs)
            # Each answer's dataset row, carried through TRL's shuffling and splitting into micro-batches.
            output["row_index"] = torch.tensor(last_scored["row_index"], device=output["advantages"].device)
            if allocating:   # one GRPO group per problem: advantages over all of the problem's answers
                rewards = torch.tensor(last_scored["rewards"], dtype=torch.float32)          # (answers,)
                problems = np.asarray(last_scored["row_index"])                               # (answers,)
                advantages = torch.zeros_like(rewards)
                for problem in np.unique(problems):
                    members = torch.from_numpy(np.flatnonzero(problems == problem))
                    group = rewards[members]
                    advantages[members] = (group - group.mean()) / (group.std() + 1e-4)       # std: Bessel, as TRL
                assert advantages.shape == output["advantages"].shape
                output["advantages"] = advantages.to(output["advantages"].device, output["advantages"].dtype)
            return output

    answers_per_step = config.problems_per_step * config.num_generations
    grpo_config = GRPOConfig(
        output_dir=checkpoint_folder,
        max_steps=config.total_train_steps,
        learning_rate=config.lr,
        lr_scheduler_type="constant_with_warmup",
        warmup_steps=math.ceil(config.warmup_ratio * config.total_train_steps),
        per_device_train_batch_size=config.micro_batch_size,
        gradient_accumulation_steps=answers_per_step // config.micro_batch_size,   # one generation batch per step
        num_generations=trl_num_generations,
        max_completion_length=config.max_completion_length,
        temperature=config.temperature,
        beta=config.beta,
        bf16=True,
        gradient_checkpointing=True,
        use_vllm=True,
        vllm_mode="colocate",
        vllm_gpu_memory_utilization=config.vllm_gpu_memory_utilization,
        logging_steps=1,
        save_strategy="steps" if config.checkpoint_every else "no",
        save_steps=config.checkpoint_every or 500,
        save_total_limit=1,
        ignore_data_skip=True,   # our sampler restores its own state; HF must not replay batches to skip them
        report_to=["wandb"] if config.wandb_project else [],
        run_name=run_name,
        seed=config.seed,
        dataloader_num_workers=0,
    )
    tokenizer = AutoTokenizer.from_pretrained(os.path.expandvars(config.model))
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    # Standard mixed precision: fp32 weights and optimizer state, bf16 autocast (bf16=True above).
    model = AutoModelForCausalLM.from_pretrained(os.path.expandvars(config.model), dtype=torch.float32)
    if uses_gradients:
        # Hooks on one Linear layer W (out x in). An answer's gradient is G = sum_t delta_t a_t^T over its tokens
        # (a_t: the layer's input, delta_t: the loss gradient at its output); its sketch is
        # R_out G R_in^T = sum_t (R_out delta_t)(R_in a_t)^T, with fixed Gaussian R (entries N(0, 1/dims)), so
        # E[<sketch_1, sketch_2>] = <G_1, G_2>. The forward hook projects a_t; a hook on the output tensor projects
        # delta_t during the backward pass (it fires once: with non-reentrant checkpointing, the tensors recomputed
        # in the backward pass are not part of the graph the gradient flows through).
        layer = model.model.layers[config.gradient_sketch_layer].mlp.down_proj
        generator = torch.Generator().manual_seed(12345)
        dims = config.gradient_sketch_dims
        projections = {"in": torch.randn(dims, layer.in_features, generator=generator) / math.sqrt(dims),     # R_in
                       "out": torch.randn(dims, layer.out_features, generator=generator) / math.sqrt(dims)}  # R_out
        forward_calls = [0]

        def forward_hook(module, module_inputs, output):
            if not output.requires_grad:
                return
            if projections["in"].device != output.device:
                projections.update({key: value.to(output.device) for key, value in projections.items()})
            order = forward_calls[0] = forward_calls[0] + 1
            with torch.autocast(device_type=output.device.type, enabled=False):   # in fp32, not bf16
                projected_input = module_inputs[0].detach().float() @ projections["in"].T              # (B, T, dims)

            def gradient_hook(gradient):                                                                 # (B, T, out)
                with torch.autocast(device_type=gradient.device.type, enabled=False):
                    projected_gradient = gradient.detach().float() @ projections["out"].T               # (B, T, dims)
                    sketch = torch.einsum("btk,btl->bkl", projected_gradient, projected_input).flatten(1)   # (B, dims^2)
                sketch_parts.append((order, sketch))

            output.register_hook(gradient_hook)

        layer.register_forward_hook(forward_hook)
    trainer = Trainer(model=model, processing_class=tokenizer, reward_funcs=[correctness_reward],
                      args=grpo_config, train_dataset=dataset, callbacks=[TeacherCallback(), CheckpointCallback(), SnapshotCallback()])
    if resume_state is None:
        log(dict(type="start", names=names, bucket_sizes=bucket_sizes, probs=teacher_state.probs.tolist()))
    start_time = time.time()
    trainer.train(resume_from_checkpoint=resume_from)
    for record in trainer.state.log_history:   # TRL's per-step metrics (reward, completion length, ...)
        log(dict(type="train", **{key: value for key, value in record.items() if isinstance(value, (int, float))}))
    log(dict(type="end", seconds=round(time.time() - start_time)))
    trainer.model.to(torch.bfloat16).save_pretrained(model_path)
    tokenizer.save_pretrained(model_path)
    print(f"saved the final model to {model_path}")
    # Training is done: mark the run finished (run_grpo.sh then skips training if the job is requeued) and
    # delete the checkpoints.
    open(os.path.join(config.out_dir, "finished"), "w").close()
    shutil.rmtree(checkpoint_folder, ignore_errors=True)


if __name__ == "__main__":
    main()
