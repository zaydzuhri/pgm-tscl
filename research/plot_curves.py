"""GRPO learning curves per config, averaged over seeds:
- left: full MATH test accuracy against GRPO step (or, with --x tokens, against the cumulative number of tokens
  processed, prompts and answers, a measure of compute), from the snapshot evaluations (runs with --snapshot_every;
  results/grpo_eval.jsonl names grpo_<config>_s<seed>_step<k>, the final model is the last step). Step 0 is the
  starting model.
- right: the fraction of groups whose 8 answers all got the same reward (no gradient), from runs/grpo/*/log.jsonl,
  as a moving average over 10 steps.
    python research/plot_curves.py --configs proportional_snapshots problem_kalman ... --out research/figures/grpo_curves.png
"""
import argparse
import glob
import json
import os
import re
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--configs", nargs="+", required=True)
    parser.add_argument("--eval", default="results/grpo_eval.jsonl")
    parser.add_argument("--start_model", default="sft_qwen_dart_math_3000_lr1e5_wu02")
    parser.add_argument("--start_eval", default="results/old_runs_eval.jsonl")
    parser.add_argument("--final_step", type=int, default=200)
    parser.add_argument("--x", default="step", choices=["step", "tokens"])
    parser.add_argument("--out", default="research/figures/grpo_curves.png")
    args = parser.parse_args()

    start_accuracy = next(100 * json.loads(line)["accuracy"] for line in open(args.start_eval)
                          if json.loads(line)["name"] == args.start_model)
    accuracy = defaultdict(lambda: defaultdict(dict))       # config -> step -> seed -> accuracy
    for line in open(args.eval):
        result = json.loads(line)
        match = re.match(r"(?:grpo_)?(.+)_s(\d+)(?:_step(\d+))?$", result["name"])   # older runs have no grpo_ prefix
        if not match or result.get("split", "test") != "test":
            continue
        config, seed, step = match.group(1), int(match.group(2)), int(match.group(3) or args.final_step)
        accuracy[config][step][seed] = 100 * result["accuracy"]

    tokens_at = defaultdict(dict)                           # config -> step -> mean cumulative tokens over seeds
    for config in args.configs:
        by_step = defaultdict(list)
        for log_path in glob.glob(f"runs/grpo/{config}_s*/log.jsonl"):
            for line in open(log_path):
                record = json.loads(line)
                if record["type"] == "train" and "num_tokens" in record:
                    by_step[record["step"]].append(record["num_tokens"])
        tokens_at[config] = {step: np.mean(values) for step, values in by_step.items()}

    figure, (left, right) = plt.subplots(1, 2, figsize=(12, 4.5))
    for config in args.configs:
        steps = sorted(accuracy[config])
        if args.x == "tokens":
            steps = [step for step in steps if step in tokens_at[config]]
        if steps:
            means = [np.mean(list(accuracy[config][step].values())) for step in steps]
            errors = [np.std(list(accuracy[config][step].values()), ddof=1) / np.sqrt(len(accuracy[config][step]))
                      if len(accuracy[config][step]) > 1 else 0 for step in steps]
            seeds = min(len(accuracy[config][step]) for step in steps)
            positions = [0] + ([tokens_at[config][step] / 1e6 for step in steps] if args.x == "tokens" else steps)
            left.errorbar(positions, [start_accuracy] + means, yerr=[0] + errors, marker="o", capsize=3,
                          label=f"{config} ({seeds} seeds)")
        curves = []
        for log_path in glob.glob(f"runs/grpo/{config}_s*/log.jsonl"):
            records = [json.loads(line) for line in open(log_path)]
            values = [record["frac_reward_zero_std"] for record in records
                      if record["type"] == "train" and "frac_reward_zero_std" in record]
            if values:
                curves.append(np.convolve(values, np.ones(10) / 10, mode="valid"))
        if curves:
            length = min(len(curve) for curve in curves)
            right.plot(np.arange(10, 10 + length), np.mean([curve[:length] for curve in curves], axis=0), label=config)
    left.set_xlabel("GRPO step" if args.x == "step" else "tokens processed (millions)"); left.set_ylabel("MATH test accuracy (%, 5,000 problems)")
    left.set_title("Test accuracy during GRPO"); left.legend(fontsize=8); left.grid(alpha=0.3)
    right.set_xlabel("GRPO step"); right.set_ylabel("fraction of groups with no gradient")
    right.set_title("Groups where all 8 answers got the same reward"); right.legend(fontsize=8); right.grid(alpha=0.3)
    figure.tight_layout()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    figure.savefig(args.out, dpi=150)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
