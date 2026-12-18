"""Figures for the poster and report.

  uv run research/plots.py grpo --configs proportional_base problem_kalman_base problem_kalman_cost_base \
      short_problems_base --out research/figures/grpo_tokens.png
  uv run research/plots.py noisy --out research/figures/sft_noisy.png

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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("figure", choices=["grpo", "noisy", "no_gradient"])
    parser.add_argument("--configs", nargs="+", default=["proportional_base", "problem_kalman_base",
                                                         "problem_kalman_cost_base", "short_problems_base"])
    parser.add_argument("--out", required=True)
    parser.add_argument("--start_accuracy", type=float, default=26.24)
    args = parser.parse_args()
    if args.figure == "grpo":
        plot_grpo(args.configs, args.out, args.start_accuracy, "results/grpo_eval.jsonl")
    elif args.figure == "no_gradient":
        plot_no_gradient(args.configs, args.out)
    else:
        plot_noisy(args.out, "results/pgm_eval.jsonl", ["sft_proportional_s0", "sft_proportional_s1"])


if __name__ == "__main__":
    main()
