"""Reproduce the decimal-addition experiment of TSCL (Matiisen et al. 2017, Sec 4.1.1, Figures 3 and 4):
an LSTM Student learns 9-digit addition while a Teacher chooses how many digits each training problem has.

    uv run train.py --config configs/sampling.json
    uv run train.py --config configs/window_greedy_abs.json --seed 1     # CLI overrides JSON

Same structure as ../train.py (the LLM version), so the two can be compared. Batch POMDP formulation
(Sec 2.2), since this is supervised learning:

  - tasks       = number of digits: task i adds two numbers of up to i digits, i = 1..9
  - action a_t  = a probability distribution over the N tasks; every training example draws its task from it
  - observation = per-task accuracies o_t = (x^(1)_t, ..., x^(N)_t) on a fixed validation set that
                  contains a uniform mix of all tasks (an answer counts only if every character is right)
  - reward      = how the scores change (the slope of the learning curve), worked out inside each Teacher

Training is one ordinary loop over optimizer steps; the Teacher acts every `teacher_every` steps:

    o_0 = observe(student) ; teacher.update(o_0)            # scores before any training
    a = teacher.distribution()
    for step in 1..total_train_steps:
        batch ~ a ; one optimizer step on the student
        if step % teacher_every == 0:                       # one Teacher timestep t (a "round")
            o_t = observe(student)
            stop if the overall validation accuracy > target_accuracy   # the paper's metric
            teacher.update(o_t) ; a = teacher.distribution()

Differences from ../train.py, where the tasks differ:
  - Problems are generated on the fly, so there is no dataset, bucket sampler or test set. The paper's
    metric is the number of rounds until the validation accuracy over all tasks exceeds 99%.
  - The validation pass costs one forward pass of 4,096 problems, so it runs every round for every
    teacher (baselines too): it is also the evaluation.
  - Constant learning rate (Adam, lr 1e-3) with gradient-norm clipping at 2, as in the authors' code.
  - Mixed precision is fp16 with loss scaling (the standard AMP recipe on GPUs without bf16): weights and
    Adam state stay in fp32, the LSTMs run in fp16.

One round = teacher_every (10) optimizer steps of batch_size (4,096) = 40,960 problems, which is one
"epoch" in the paper's figures.
"""
import argparse
import dataclasses
import json
import os
import time
from contextlib import nullcontext
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import data
import plot
import teachers


@dataclass
class Config:
    # --- Student (model) and tasks (data) ---
    max_digits: int = 9                 # N tasks: task i adds two numbers of up to i digits, i = 1..max_digits
    hidden_size: int = 128              # units of the encoder and of the decoder LSTM
    invert: bool = True                 # feed the query reversed, as the authors' code does
    val_size: int = 4096                # validation problems, a uniform mix of all tasks (fixed for the run)
    # --- Teacher ---
    teacher: str = "uniform"            # see teachers.TEACHERS
    teacher_kwargs: dict = field(default_factory=dict)   # e.g. {"policy": "boltzmann", "use_abs": true}
    teacher_every: int = 10             # optimizer steps per Teacher timestep (10 x 4,096 = 40,960 problems, the paper's "epoch")
    # --- Training budget ---
    total_train_steps: int = 200_000    # 20,000 rounds, the cap in the paper's Figure 3
    batch_size: int = 4096
    lr: float = 1e-3                    # Adam, Keras defaults otherwise
    max_grad_norm: float = 2.0          # global gradient-norm clipping (clipnorm=2 in the authors' code)
    amp: bool = True                    # fp16 autocast + loss scaling on CUDA (4.5x faster on an RTX 8000, which has no bf16); false = fp32 like the authors
    target_accuracy: float = 0.99       # "solved" once the overall validation accuracy exceeds this
    stop_when_solved: bool = True
    # --- Logging ---
    print_every: int = 100              # rounds between printed progress lines (every round is logged to log.jsonl)
    plot_every: int = 500               # rounds between redrawing this run's Figure 4 (out_dir/figure4.png, also sent to wandb); 0 = only at the end
    seed: int = 0
    data_seed: int = 0                  # fixes the validation set, so all runs are scored on the same problems
    out_dir: str = ""                   # default: runs/<config-name>_s<seed>
    wandb_project: str = "pgm-tscl-addition"   # empty string = no wandb logging (log.jsonl is always written)
    wandb_entity: str = ""


def load_config():
    """Config values come from: dataclass defaults, then the --config JSON file, then any --key value CLI flags."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None, help="JSON file with Config fields")
    for config_field in dataclasses.fields(Config):
        parse_type = {bool: lambda text: text.lower() in ("1", "true", "yes"),
                      dict: json.loads}.get(config_field.type, config_field.type)
        parser.add_argument(f"--{config_field.name}", type=parse_type, default=None)
    cli_args = vars(parser.parse_args())
    config_path = cli_args.pop("config")
    values = {}
    if config_path:
        with open(config_path) as config_file:
            values = json.load(config_file)
        unknown_keys = set(values) - {config_field.name for config_field in dataclasses.fields(Config)}
        if unknown_keys:
            raise ValueError(f"unknown config keys: {unknown_keys}")
    values.update({key: value for key, value in cli_args.items() if value is not None})
    config = Config(**values)
    if not config.out_dir:
        run_name = os.path.splitext(os.path.basename(config_path))[0] if config_path else config.teacher
        config.out_dir = os.path.join("runs", f"{run_name}_s{config.seed}")
    return config


# ----------------------------------------------------------------------------- Student (model)
def get_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class AdditionLSTM(nn.Module):
    """The Keras addition_rnn model used by the authors (Appendix C): an encoder LSTM reads the one-hot
    query; its last output (not its hidden state) is repeated as the input of every decoder step; a
    decoder LSTM and a linear layer give one character distribution per answer position."""

    def __init__(self, hidden_size, answer_length):
        super().__init__()
        self.answer_length = answer_length
        self.encoder = nn.LSTM(data.NUM_CHARS, hidden_size, batch_first=True)
        self.decoder = nn.LSTM(hidden_size, hidden_size, batch_first=True)
        self.output = nn.Linear(hidden_size, data.NUM_CHARS)
        self.reset_parameters_like_keras()

    def reset_parameters_like_keras(self):
        """Keras 2 defaults: glorot_uniform input kernels, orthogonal recurrent kernels, zero biases except
        a forget-gate bias of 1 (unit_forget_bias). PyTorch's own LSTM default is uniform(+-1/sqrt(H)).
        Gate order is (input, forget, cell, output) in both libraries."""
        for lstm in (self.encoder, self.decoder):
            hidden_size = lstm.hidden_size
            nn.init.xavier_uniform_(lstm.weight_ih_l0)          # (4H, input) = Keras kernel (input, 4H) transposed
            nn.init.orthogonal_(lstm.weight_hh_l0)              # (4H, H)
            nn.init.zeros_(lstm.bias_ih_l0)
            nn.init.zeros_(lstm.bias_hh_l0)
            with torch.no_grad():
                lstm.bias_ih_l0[hidden_size:2 * hidden_size] = 1.0   # forget gate (PyTorch adds bias_ih and bias_hh)
        nn.init.xavier_uniform_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, query):
        """query: (B, Q) int64 character indices -> logits: (B, A, C), C = number of characters."""
        one_hot = F.one_hot(query, data.NUM_CHARS).float()                     # (B, Q, C)
        encoded, _ = self.encoder(one_hot)                                     # (B, Q, H)
        repeated = encoded[:, -1:].expand(-1, self.answer_length, -1)          # (B, A, H) last output, repeated
        decoded, _ = self.decoder(repeated.contiguous())                       # (B, A, H)
        return self.output(decoded)                                            # (B, A, C)


def forward_loss(model, query, answer):
    """Mean cross-entropy over every answer position (padding spaces included, as in Keras), plus whether
    each whole answer is right.  query: (B, Q), answer: (B, A) -> loss (), correct: (B,) bool."""
    logits = model(query)                                                      # (B, A, C)
    loss = F.cross_entropy(logits.flatten(0, 1), answer.flatten())             # (B*A, C), (B*A,) -> ()
    correct = (logits.argmax(dim=-1) == answer).all(dim=1)                     # (B,)
    return loss, correct


# ----------------------------------------------------------------------------- evaluation
@torch.no_grad()
def evaluate_accuracy(model, query, answer, task_ids, num_tasks, autocast):
    """Full-number accuracy (every answer character right), per task and overall.
    query: (V, Q), answer: (V, A), task_ids: (V,) -> per-task accuracy (N,) numpy, overall accuracy float.
    A task with no validation problems gets NaN."""
    model.eval()
    with autocast:
        _, correct = forward_loss(model, query, answer)                        # (V,) bool
    model.train()
    correct_per_task = torch.bincount(task_ids, weights=correct.float(), minlength=num_tasks)   # (N,)
    count_per_task = torch.bincount(task_ids, minlength=num_tasks).float()                       # (N,)
    per_task = (correct_per_task / count_per_task).double().cpu().numpy()      # (N,), NaN where count is 0
    return per_task, float(correct.float().mean())


# ----------------------------------------------------------------------------- main: the Teacher-Student loop
def main():
    config = load_config()
    os.makedirs(config.out_dir, exist_ok=True)
    with open(os.path.join(config.out_dir, "config.json"), "w") as config_file:
        json.dump(dataclasses.asdict(config), config_file, indent=2)
    log_file = open(os.path.join(config.out_dir, "log.jsonl"), "w")   # a re-run of the same config starts a fresh log
    num_tasks = config.max_digits
    task_names = [f"{digits}-digit" for digits in range(1, num_tasks + 1)]
    wandb_run = None
    if config.wandb_project:
        import wandb
        run_name = os.path.basename(os.path.normpath(config.out_dir))
        wandb_run = wandb.init(project=config.wandb_project, entity=config.wandb_entity or None, name=run_name,
                               group=run_name.rsplit("_s", 1)[0],   # all seeds of one config, e.g. "sampling"
                               config=dataclasses.asdict(config), dir=config.out_dir)

    def log(record_type, **fields):
        log_file.write(json.dumps({"type": record_type, **fields}) + "\n")
        if wandb_run is None:
            return
        # wandb wants flat numbers, so per-task lists become one metric per task, e.g. round/probs/3-digit.
        # The wandb step is the round (the paper's "epoch"); the optimizer step is logged as a metric.
        metrics = {"step": fields["step"]}
        for key, value in fields.items():
            if key in ("step", "round", "solved_round") or value is None:
                continue
            if isinstance(value, list):
                metrics.update({f"{record_type}/{key}/{name}": number for name, number in zip(task_names, value)})
            elif isinstance(value, dict):
                metrics.update({f"{record_type}/{key}/{name}": number for name, number in value.items()})
            else:
                metrics[f"{record_type}/{key}"] = value
        wandb_run.log(metrics, step=fields["round"])

    torch.manual_seed(config.seed)
    np.random.seed(config.seed)
    device = get_device()
    torch.backends.cudnn.benchmark = True
    use_amp = config.amp and device == "cuda"
    autocast = torch.autocast("cuda", dtype=torch.float16) if use_amp else nullcontext()
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)   # loss scaling keeps small fp16 gradients from underflowing

    # --- Student ---
    model = AdditionLSTM(config.hidden_size, data.answer_length(config.max_digits)).to(device)
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr)

    # --- Tasks: a fixed validation set (uniform over tasks); training problems are generated per batch ---
    val_generator = torch.Generator(device=device).manual_seed(config.data_seed)
    val_task_ids = data.sample_task_ids(torch.full((num_tasks,), 1.0 / num_tasks, device=device),
                                        config.val_size, val_generator)                       # (V,)
    val_query, val_answer = data.make_problems(val_task_ids, config.max_digits, val_generator, config.invert)  # (V, Q), (V, A)
    train_generator = torch.Generator(device=device).manual_seed(config.seed)
    print(f"device={device} tasks={task_names} val/task={torch.bincount(val_task_ids, minlength=num_tasks).tolist()}")
    print(f"example: {data.decode(val_query[0])!r} -> {data.decode(val_answer[0])!r}")

    # --- Teacher ---
    teacher = teachers.make_teacher(config.teacher, num_tasks, seed=config.seed, **config.teacher_kwargs)

    # Budget counters. Compare runs at equal `examples` (= rounds x 40,960), not equal wall-clock.
    step, teacher_step, examples = 0, 0, 0
    round_loss_sum = torch.zeros((), device=device)       # summed over the optimizer steps of the current round
    round_correct_sum = torch.zeros((), device=device)    # sum of per-step training accuracies in the current round

    def draw_figure4():
        """This run's task distribution over time (the paper's Figure 4) -> out_dir/figure4.png, and to wandb."""
        log_file.flush()
        figure_path = os.path.join(config.out_dir, "figure4.png")
        plot.plot_figure4(config.out_dir, figure_path, window=100, verbose=False)
        if wandb_run is not None:
            import wandb
            wandb_run.log({"figure4": wandb.Image(figure_path)}, step=teacher_step)

    def observe_and_log(task_probs, train_loss=None, train_accuracy=None):
        """Observe o_t (per-task validation accuracy) and log the round. Returns (scores (N,), overall accuracy)."""
        scores, val_accuracy = evaluate_accuracy(model, val_query, val_answer, val_task_ids, num_tasks, autocast)
        log("round", round=teacher_step, step=step, examples=examples, val_acc=round(val_accuracy, 5),
            scores=np.round(scores, 5).tolist(), probs=np.round(task_probs, 5).tolist(),
            train_loss=train_loss, train_acc=train_accuracy,
            **{key: np.round(value, 6).tolist() if isinstance(value, list) else value
               for key, value in teacher.state().items()})
        return scores, val_accuracy

    # o_0: score every task once before training, so the first reward (a score change) can be computed.
    task_probs = np.full(num_tasks, 1.0 / num_tasks)   # only logged with o_0; no batch is drawn from it
    scores, val_accuracy = observe_and_log(task_probs)
    # The Kalman teachers (../pgm_teachers.py) also take the sampling variance of each score: binomial,
    # p (1 - p) / (validation problems of the task), with p clipped to [0.05, 0.95].
    val_counts = torch.bincount(val_task_ids, minlength=num_tasks).cpu().numpy()             # (N,)
    def update_teacher(scores, train_accuracy=None):
        if getattr(teacher, "uses_score_variances", False):
            clipped = np.clip(scores, 0.05, 0.95)
            teacher.update(scores, score_variances=clipped * (1 - clipped) / val_counts)
        else:
            teacher.update(scores, train_accuracy)
    update_teacher(scores)
    # Action a_0: the Teacher's first distribution over the N tasks. It is kept until the next Teacher timestep.
    task_probs = teacher.distribution()                                        # (N,) sums to 1
    task_probs_tensor = torch.tensor(task_probs, dtype=torch.float32, device=device)

    solved_round = None
    start_time = time.time()
    for step in range(1, config.total_train_steps + 1):
        # Sample which task each example comes from (according to the current action), then generate the
        # problems.  task_ids: (B,), query: (B, Q), answer: (B, A)   with B = batch_size
        task_ids = data.sample_task_ids(task_probs_tensor, config.batch_size, train_generator)
        query, answer = data.make_problems(task_ids, config.max_digits, train_generator, config.invert)

        # From here on it is a normal training step.
        with autocast:
            loss, correct = forward_loss(model, query, answer)                 # (), (B,)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)                                             # clip the true gradients, not the scaled ones
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
        scaler.step(optimizer)                                                 # skipped if a gradient overflowed
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        examples += config.batch_size
        round_loss_sum += loss.detach()
        round_correct_sum += correct.float().mean()

        # Teacher timestep t: observe o_t, update, and choose the action a_t for the next teacher_every steps.
        if step % config.teacher_every == 0:
            teacher_step += 1
            train_loss = float(round_loss_sum) / config.teacher_every
            # Training accuracy over the round's batches, measured before each update (Keras' epoch metric).
            # Only the manual curricula use it, to decide when to move to their next stage.
            train_accuracy = float(round_correct_sum) / config.teacher_every
            round_loss_sum.zero_()
            round_correct_sum.zero_()
            scores, val_accuracy = observe_and_log(task_probs, round(train_loss, 5), round(train_accuracy, 5))
            if teacher_step % config.print_every == 0:
                seconds_per_round = (time.time() - start_time) / teacher_step
                print(f"round {teacher_step} (step {step}) loss={train_loss:.4f} train_acc={train_accuracy:.3f} "
                      f"val_acc={val_accuracy:.3f} scores={np.round(scores, 2).tolist()} "
                      f"probs={np.round(task_probs, 2).tolist()} ({seconds_per_round:.3f}s/round)", flush=True)
                log_file.flush()
            if val_accuracy > config.target_accuracy and solved_round is None:
                solved_round = teacher_step
                log("solved", round=teacher_step, step=step, examples=examples, val_acc=val_accuracy)
                print(f"solved: validation accuracy {val_accuracy:.4f} > {config.target_accuracy} "
                      f"after {teacher_step} rounds ({step} steps, {time.time() - start_time:.0f}s)", flush=True)
                if config.stop_when_solved:
                    break
            if config.plot_every and teacher_step % config.plot_every == 0:
                draw_figure4()
            update_teacher(scores, train_accuracy)
            task_probs = teacher.distribution()                                # (N,) sums to 1
            task_probs_tensor = torch.tensor(task_probs, dtype=torch.float32, device=device)

    log("end", round=teacher_step, step=step, examples=examples, solved_round=solved_round,
        seconds=round(time.time() - start_time, 1))
    print(f"finished after {teacher_step} rounds; solved_round={solved_round} ({time.time() - start_time:.0f}s)")
    draw_figure4()
    log_file.close()
    if wandb_run is not None:
        wandb_run.finish()


if __name__ == "__main__":
    main()
