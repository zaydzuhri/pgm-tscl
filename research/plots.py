"""Figures for the poster and report.

  uv run research/plots.py grpo --configs proportional_base problem_kalman_base problem_kalman_cost_base \
      short_problems_base --out research/figures/grpo_tokens.png
  uv run research/plots.py noisy --out research/figures/sft_noisy.png
  uv run research/plots.py sft_ablations --out research/figures/sft_ablations.png

grpo:  MATH test accuracy against tokens processed (prompts and answers), mean over seeds, one line per config.
noisy: MATH test accuracy of SFT with a bucket of corrupted examples, one bar per method (mean over seeds, with
       each seed as a dot), and the clean-data result as a reference line.
"""
import argparse
import json
import os
import re
import sys
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import efficiency

# Categorical slots in fixed order (light mode), chart chrome and inks.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
PRIMARY_INK, SECONDARY_INK, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
LABELS = {
    "proportional_base": "random problems",
    "problem_kalman_base": "per-problem Kalman teacher",
    "problem_kalman_cost_base": "cost-aware Kalman teacher",
    "problem_kalman_cost_thompson_base": "cost-aware, Thompson sampling",
    "short_problems_base": "fixed: short problems",
    "short_to_long_base": "fixed: short to long",
    "proportional_base_long": "random problems",
    "problem_kalman_base_long": "per-problem Kalman teacher",
    "problem_kalman_cost_base_long": "cost-aware Kalman teacher",
    "problem_kalman_cost_thompson_base_long": "cost-aware, Thompson sampling",
    "short_problems_base_long": "fixed: short problems",
    "short_to_long_base_long": "fixed: short to long",
}


def style(axis):
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axis.spines[side].set_color(AXIS)
    axis.tick_params(colors=SECONDARY_INK, labelsize=9)
    axis.grid(True, color=GRID, linewidth=0.8)
    axis.set_axisbelow(True)


def plot_grpo(configs, out, start_accuracy, eval_path):
    runs = efficiency.load_runs(configs, eval_path)
    figure, axis = plt.subplots(figsize=(6.4, 4.2), dpi=200)
    style(axis)
    for slot, config in enumerate(configs):
        by_seed = runs[config]
        if not by_seed:
            continue
        points = efficiency.mean_curve(by_seed, start_accuracy)            # (S + 1, 2) tokens, accuracy
        tokens, accuracy = points[:, 0] / 1e6, points[:, 1]
        label = f"{LABELS.get(config, config)} ({len(by_seed)} seed{'s' if len(by_seed) > 1 else ''})"
        axis.plot(tokens[1:], accuracy[1:], color=SERIES[slot], linewidth=2, marker="o", markersize=5,
                  markeredgecolor="white", markeredgewidth=1.5, label=label)
    axis.set_xlabel("tokens processed (millions)", color=SECONDARY_INK, fontsize=10)
    axis.set_ylabel("MATH test accuracy (%)", color=SECONDARY_INK, fontsize=10)
    axis.legend(frameon=False, fontsize=8.5, labelcolor=PRIMARY_INK, loc="lower right")
    figure.tight_layout()
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    figure.savefig(out)
    print("wrote", out)


def plot_noisy(out, eval_path, clean_names):
    """Dot plots, one panel per setting (1 or 5 corrupted buckets): one row per method, each seed a small dot, the
    mean a large dot with its value. Ordinary SFT trains on the same data in both settings."""
    accuracy = {}
    for line in open(eval_path):
        record = json.loads(line)
        accuracy[record["name"]] = 100 * record["accuracy"]
    methods = [("sft_proportional", "ordinary SFT on all data"), ("uniform", "uniform over buckets"),
               ("online_greedy_abs_loss", "TSCL Online"), ("online_target_loss", "TSCL Online, target reward"),
               ("kalman_full_loss", "Kalman transfer teacher")]
    panels = [("noisy", "1 corrupted bucket (6 buckets)"), ("noisy5", "5 corrupted buckets (10 buckets)")]
    figure, axes = plt.subplots(1, 2, figsize=(9.6, 3.4), dpi=200, sharey=True)
    clean = [accuracy[name] for name in clean_names if name in accuracy]
    for axis, (setting, title) in zip(axes, panels):
        style(axis)
        axis.grid(False, axis="y")
        for value, label in [(26.24, "base model"), (np.mean(clean), "clean data only")]:
            axis.axvline(value, color=AXIS, linewidth=1, linestyle="--", zorder=1)
            axis.text(value, -0.85, f"{label}: {value:.1f}", ha="center", va="center", color=SECONDARY_INK, fontsize=7.5)
        for row, (method, label) in enumerate(methods):
            prefix = "noisy" if method == "sft_proportional" else setting
            values = [value for name, value in accuracy.items() if re.fullmatch(rf"{prefix}_{method}_s\d+", name)]
            if not values:
                continue
            axis.scatter(values, np.full(len(values), row), s=16, color=SERIES[0], alpha=0.5, zorder=2, linewidths=0)
            axis.scatter([np.mean(values)], [row], s=70, color=SERIES[0], edgecolors="white", linewidths=1.5, zorder=3)
            axis.text(max(values) + 0.5, row, f"{np.mean(values):.1f}", ha="left", va="center", color=PRIMARY_INK, fontsize=8.5)
        axis.set_yticks(range(len(methods)), [label for _, label in methods], fontsize=9, color=PRIMARY_INK)
        axis.set_ylim(-1.2, len(methods) - 0.5)
        axis.set_xlim(24, 45)
        axis.set_title(title, color=PRIMARY_INK, fontsize=10)
        axis.set_xlabel("MATH test accuracy (%); small dots are seeds", color=SECONDARY_INK, fontsize=9)
    axes[0].invert_yaxis()
    figure.tight_layout()
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    figure.savefig(out)
    print("wrote", out)


def plot_no_gradient(configs, out, window=50):
    """Share of trained problems whose answers were all right or all wrong (no gradient), per window of steps,
    mean over seeds, one line per config."""
    import glob
    figure, axis = plt.subplots(figsize=(6.4, 3.8), dpi=200)
    style(axis)
    for slot, config in enumerate(configs):
        shares = defaultdict(list)                                   # window index -> per-problem no-gradient flags
        for path in glob.glob(f"runs/grpo/{config}_s*/problems.jsonl"):
            for line in open(path):
                record = json.loads(line)
                correct, count = np.array(record["correct"]), np.array(record["count"])
                shares[(record["step"] - 1) // window] += list((correct == 0) | (correct == count))
        if not shares:
            continue
        windows = sorted(shares)
        steps = [(index + 0.5) * window for index in windows]
        values = [100 * np.mean(shares[index]) for index in windows]
        axis.plot(steps, values, color=SERIES[slot], linewidth=2, label=LABELS.get(config, config))
    axis.set_xlabel("GRPO step", color=SECONDARY_INK, fontsize=10)
    axis.set_ylabel("problems with no gradient (%)", color=SECONDARY_INK, fontsize=10)
    axis.set_ylim(0, 100)
    axis.legend(frameon=False, fontsize=8.5, labelcolor=PRIMARY_INK, loc="upper left")
    figure.tight_layout()
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    figure.savefig(out)
    print("wrote", out)


# SFT ablations at 3,000 steps. Seed 0 of ordinary SFT and of TSCL every 50 steps are older runs with the same settings.
SFT_RUNS = {
    "sft": ["runs/sft_qwen_dart_math_3000_lr1e5_wu02", "runs/pgm/sft_proportional_3000_s1", "runs/pgm/sft_proportional_3000_s2"],
    "every50": ["runs/tscl_online_qwen_dart_math_3000_lr1e5_wu02", "runs/pgm/tscl_online_boltzmann_every50_s1",
                "runs/pgm/tscl_online_boltzmann_every50_s2"],
}
for key, pattern in [("every10", "tscl_online_boltzmann_every10_s{}"), ("every100", "tscl_online_boltzmann_every100_s{}"),
                     ("every200", "tscl_online_boltzmann_every200_s{}"), ("subject", "tscl_online_boltzmann_every50_subject_s{}"),
                     ("accuracy_and_loss", "tscl_online_boltzmann_every50_accuracy_and_loss_s{}"),
                     ("sft_bs64", "sft_proportional_3000_bs64_s{}"), ("sft_bs128", "sft_proportional_3000_bs128_s{}"),
                     ("sft_bs256", "sft_proportional_3000_bs256_s{}"), ("tscl_bs64", "tscl_online_boltzmann_every50_bs64_s{}"),
                     ("tscl_bs128", "tscl_online_boltzmann_every50_bs128_s{}"), ("tscl_bs256", "tscl_online_boltzmann_every50_bs256_s{}")]:
    SFT_RUNS[key] = [f"runs/pgm/{pattern.format(seed)}" for seed in range(3)]
BASELINE_INK = "#666666"   # ordinary SFT, the reference line in every panel


def sft_curves(key, eval_path):
    """MATH-500 accuracy during training (mean and standard error over the seeds that reached each step), and the
    final full-MATH-test accuracy of the finished seeds."""
    final = {}
    for path in [eval_path, "results/old_runs_eval.jsonl"]:
        for line in open(path):
            record = json.loads(line)
            final.setdefault(record["name"], 100 * record["accuracy"])
    by_step = defaultdict(list)
    finished = []
    for run in SFT_RUNS[key]:
        log_path = os.path.join(run, "log.jsonl")
        if not os.path.exists(log_path):
            continue
        for line in open(log_path):
            record = json.loads(line)
            if record["type"] == "eval":
                by_step[record["step"]].append(100 * record["test_acc"])
        if os.path.basename(run) in final:
            finished.append(final[os.path.basename(run)])
    steps = np.array(sorted(by_step))
    mean = np.array([np.mean(by_step[step]) for step in steps])
    error = np.array([np.std(by_step[step], ddof=1) / np.sqrt(len(by_step[step])) if len(by_step[step]) > 1 else 0
                      for step in steps])
    return steps, mean, error, finished, len(SFT_RUNS[key])


def draw_curve(axis, key, label, color, eval_path, linestyle="-"):
    steps, mean, error, finished, planned = sft_curves(key, eval_path)
    if not len(steps):
        return
    if len(finished) == planned or (planned == 3 and key == "every10" and finished):
        seeds = f"{len(finished)} seed{'s' if len(finished) > 1 else ''}"
    else:
        seeds = f"{len(finished)} of {planned} seeds done"
    final = f", final {np.mean(finished):.1f}" if finished else ""
    trained = steps > 0                     # step 0 (the base model, 27.2%) would flatten the rest of the curve
    steps, mean, error = steps[trained], mean[trained], error[trained]
    axis.fill_between(steps, mean - error, mean + error, color=color, alpha=0.12, linewidth=0)
    axis.plot(steps, mean, color=color, linewidth=2, linestyle=linestyle, label=f"{label} ({seeds}{final})")


def plot_sft_ablations(out, eval_path):
    """Four panels of MATH-500 accuracy during training (mean over seeds, band = standard error over seeds), each with
    ordinary SFT as the reference. The legend gives the final accuracy on the full MATH test set."""
    panels = [
        ("How often the teacher acts", [("every10", "TSCL, every 10 steps"), ("every50", "TSCL, every 50 steps"),
                                        ("every100", "TSCL, every 100 steps"), ("every200", "TSCL, every 200 steps")]),
        ("Buckets", [("every50", "TSCL, 5 levels"), ("subject", "TSCL, 7 subjects")]),
        ("Teacher's score", [("every50", "TSCL, validation accuracy"), ("accuracy_and_loss", "TSCL, validation accuracy + loss")]),
    ]
    figure, axes = plt.subplots(2, 2, figsize=(12, 8.4), dpi=200, sharey=True)
    for axis, (title, curves) in zip(axes.flat, panels):
        style(axis)
        draw_curve(axis, "sft", "ordinary SFT", BASELINE_INK, eval_path)
        for slot, (key, label) in enumerate(curves):
            draw_curve(axis, key, label, SERIES[slot], eval_path)
        axis.set_title(title, color=PRIMARY_INK, fontsize=11)
    axis = axes.flat[3]
    style(axis)
    batch_colors = {32: SERIES[0], 64: SERIES[1], 128: SERIES[2]}   # distinct hues: a one-hue ramp made the six lines unreadable
    for batch_size, color in batch_colors.items():
        suffix = "" if batch_size == 32 else f"_bs{batch_size}"
        draw_curve(axis, "sft" + suffix, f"ordinary SFT, batch {batch_size}", color, eval_path)
        draw_curve(axis, ("every50" if batch_size == 32 else "tscl" + suffix), f"TSCL, batch {batch_size}", color,
                   eval_path, linestyle="--")
    axis.set_title("Batch size (3,000 steps each, so larger batches see more data)", color=PRIMARY_INK, fontsize=11)
    for axis in axes.flat:
        axis.set_xlim(0, 3000)
        axis.set_ylim(33, 46)
        axis.legend(frameon=False, fontsize=8.5, labelcolor=PRIMARY_INK, loc="lower right")
    for axis in axes[1]:
        axis.set_xlabel("training step (batch of 32 examples unless noted)", color=SECONDARY_INK, fontsize=10)
    for axis in axes[:, 0]:
        axis.set_ylabel("MATH-500 accuracy (%)", color=SECONDARY_INK, fontsize=10)
    figure.text(0.5, 0.005, "Lines: MATH-500 accuracy every 200 steps, mean over seeds; bands: standard error over seeds. "
                "The base model scores 27.2% before training.\n\"final\" is the accuracy on the full MATH test set "
                "(5,000 problems) after 3,000 steps, mean over the finished seeds.",
                ha="center", va="bottom", color=SECONDARY_INK, fontsize=9)
    figure.tight_layout(rect=(0, 0.04, 1, 1))
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    figure.savefig(out)
    print("wrote", out)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("figure", choices=["grpo", "noisy", "no_gradient", "sft_ablations"])
    parser.add_argument("--configs", nargs="+", default=["proportional_base", "problem_kalman_base",
                                                         "problem_kalman_cost_base", "short_problems_base"])
    parser.add_argument("--out", required=True)
    parser.add_argument("--start_accuracy", type=float, default=26.24)
    args = parser.parse_args()
    if args.figure == "grpo":
        plot_grpo(args.configs, args.out, args.start_accuracy, "results/grpo_eval.jsonl")
    elif args.figure == "no_gradient":
        plot_no_gradient(args.configs, args.out)
    elif args.figure == "sft_ablations":
        plot_sft_ablations(args.out, "results/pgm_eval.jsonl")
    else:
        plot_noisy(args.out, "results/pgm_eval.jsonl", ["sft_proportional_s0", "sft_proportional_s1"])


if __name__ == "__main__":
    main()
