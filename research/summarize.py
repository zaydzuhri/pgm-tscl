"""Summarize a teacher comparison: one row per config, averaged over seeds.

Reads the full MATH test results (from eval_vllm.py) and runs/<kind>/<config>_s<seed>/log.jsonl:
- SFT (train.py): final validation loss and the mixture of training examples drawn per level.
- GRPO (train_grpo.py): mean training reward, the fraction of groups whose answers all got the same reward
  (these give no gradient), and the mixture of problems drawn per level.
    uv run python research/summarize.py                                   # SFT
    uv run python research/summarize.py --eval results/grpo_eval.jsonl --runs runs/grpo
"""
import argparse
import glob
import json
import os
import re
from collections import defaultdict

import numpy as np


def config_and_seed(run_name):
    run_name = run_name.removeprefix("grpo_")   # GRPO models are saved as grpo_<config>_s<seed>
    match = re.match(r"(.+)_s(\d+)$", run_name)
    return (match.group(1), int(match.group(2))) if match else (run_name, 0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval", default="results/pgm_eval.jsonl")
    parser.add_argument("--runs", default="runs/pgm")
    args = parser.parse_args()

    rows = defaultdict(lambda: defaultdict(list))   # config -> metric -> list over seeds
    if os.path.exists(args.eval):
        for line in open(args.eval):
            result = json.loads(line)
            if "_step" in result["name"] or result.get("split", "test") != "test":
                continue   # snapshots during training (see research/plot_curves.py) and train-set sampling
            config, seed = config_and_seed(result["name"])
            rows[config]["test_accuracy"].append(100 * result["accuracy"])
            rows[config]["math500_accuracy"].append(100 * result["math500_accuracy"])
            rows[config]["seeds_evaluated"].append(seed)
    for log_path in sorted(glob.glob(os.path.join(args.runs, "*", "log.jsonl"))):
        config, seed = config_and_seed(os.path.basename(os.path.dirname(log_path)))
        records = [json.loads(line) for line in open(log_path)]
        val_records = [record for record in records if record["type"] == "val"]
        train_records = [record for record in records if record["type"] == "train" and "step" in record]
        round_records = [record for record in records if record["type"] == "round"]
        if not train_records:
            continue
        rows[config]["last_step"].append(train_records[-1]["step"])
        if val_records:
            rows[config]["final_val_loss"].append(val_records[-1]["loss"])
        if "drawn" in train_records[-1]:   # SFT: examples drawn per level so far
            drawn = np.array(train_records[-1]["drawn"], dtype=np.float64)
        else:   # GRPO: sampled answers per level, summed over the teacher's rounds
            drawn = np.sum([record["counts"] for record in round_records], axis=0).astype(np.float64)
        rows[config]["mixture"].append(drawn / drawn.sum())
        rewards = [record["reward"] for record in train_records if "reward" in record]
        if rewards:
            rows[config]["train_reward"].append(np.mean(rewards))
            rows[config]["zero_std_fraction"].append(np.mean([record["frac_reward_zero_std"] for record in train_records
                                                              if "frac_reward_zero_std" in record]))

    grpo = any("train_reward" in metrics for metrics in rows.values())
    middle = f"{'train reward':>16s} {'no-gradient groups':>19s}" if grpo else f"{'val loss':>16s}"
    print(f"{'config':26s} {'seeds':>5s} {'test acc (5000)':>18s} {'MATH-500':>14s} {middle} {'last step':>9s}  mixture used (L1..L5)")
    for config in sorted(rows):
        metrics = rows[config]

        def mean_and_spread(name, digits=1):
            values = np.array(metrics.get(name, []), dtype=np.float64)
            if len(values) == 0:
                return "-"
            spread = values.std(ddof=1) / np.sqrt(len(values)) if len(values) > 1 else float("nan")
            return f"{values.mean():.{digits}f} ± {spread:.{digits}f}"
        mixture = np.mean(metrics["mixture"], axis=0) if metrics.get("mixture") else None
        print(f"{config:26s} {len(metrics.get('test_accuracy', [])):>5d} {mean_and_spread('test_accuracy'):>18s} "
              f"{mean_and_spread('math500_accuracy'):>14s} "
              + (f"{mean_and_spread('train_reward', 3):>16s} {mean_and_spread('zero_std_fraction', 3):>19s} " if grpo
                 else f"{mean_and_spread('final_val_loss', 4):>16s} ") +
              f"{int(np.max(metrics['last_step'])) if metrics.get('last_step') else 0:>9d}  "
              f"{np.round(mixture, 2).tolist() if mixture is not None else '-'}")
    print("(± is the standard error over seeds; the sampling error of one full-test evaluation is about ±0.7 points)")


if __name__ == "__main__":
    main()
