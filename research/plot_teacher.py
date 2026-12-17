"""Figure-4-style plots of what a teacher did during a run (SFT runs/pgm/* or GRPO runs/grpo/*).

Top: the teacher's distribution over task buckets (stacked areas) against the optimizer step.
Bottom: the per-bucket score the teacher saw: validation loss (SFT) or success rate of the sampled answers (GRPO),
smoothed with a moving average.
    uv run python research/plot_teacher.py runs/pgm/kalman_full_loss_s0 runs/grpo/kalman_learnability_s0 --out research/figures/teachers.png
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load_series(run_dir):
    """Returns (names, steps of the action (S,), probs (S, N), steps of the scores (R,), scores (R, N), score label)."""
    records = [json.loads(line) for line in open(os.path.join(run_dir, "log.jsonl"))]
    names = next((record["names"] for record in records if "names" in record), None)
    is_grpo = any(record["type"] == "start" for record in records)
    if is_grpo:
        start = next(record for record in records if record["type"] == "start")
        rounds = [record for record in records if record["type"] == "round"]
        action_steps = [0] + [record["step"] for record in rounds]
        probs = [start["probs"]] + [record["probs"] for record in rounds]
        score_steps = [record["step"] for record in rounds]
        scores = [[np.nan if score is None else score for score in record["scores"]] for record in rounds]
        label = "success rate of sampled answers"
    else:
        train = [record for record in records if record["type"] == "train"]
        val = [record for record in records if record["type"] == "val"]
        action_steps = [record["step"] for record in train]
        probs = [record["probs"] for record in train]
        score_steps = [record["step"] for record in val]
        scores = [record["loss_by_bucket"] for record in val]
        label = "validation loss"
        names = names or [f"L{index + 1}" for index in range(len(probs[0]))]
    return names, np.array(action_steps), np.array(probs), np.array(score_steps), np.array(scores, dtype=np.float64), label


def moving_average_ignoring_nan(values, window):
    """(R, N) -> (R, N): mean of the last `window` non-NaN values in each column."""
    smoothed = np.full_like(values, np.nan)
    for row in range(len(values)):
        block = values[max(0, row - window + 1):row + 1]
        with np.errstate(all="ignore"):
            smoothed[row] = np.nanmean(block, axis=0)
    return smoothed


def plot_run(axes_top, axes_bottom, run_dir, window):
    names, action_steps, probs, score_steps, scores, label = load_series(run_dir)
    colors = plt.cm.viridis(np.linspace(0, 0.9, len(names)))
    axes_top.stackplot(action_steps, probs.T, colors=colors, labels=names, step="post")
    axes_top.set_ylim(0, 1)
    axes_top.set_ylabel("probability")
    axes_top.set_title(os.path.basename(os.path.normpath(run_dir)), fontsize=10)
    smoothed = moving_average_ignoring_nan(scores, window) if label.startswith("success") else scores
    for task_id, name in enumerate(names):
        axes_bottom.plot(score_steps, smoothed[:, task_id], color=colors[task_id], label=name)
    axes_bottom.set_ylabel(label)
    axes_bottom.set_xlabel("optimizer step")
    return names


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+")
    parser.add_argument("--out", required=True)
    parser.add_argument("--window", type=int, default=5, help="moving-average window (rounds) for GRPO success rates")
    args = parser.parse_args()
    figure, axes = plt.subplots(2, len(args.runs), figsize=(4 * len(args.runs), 5), sharex="col", squeeze=False)
    for column, run_dir in enumerate(args.runs):
        names = plot_run(axes[0, column], axes[1, column], run_dir, args.window)
    axes[0, -1].legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=8)
    figure.tight_layout()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    figure.savefig(args.out, dpi=130)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
