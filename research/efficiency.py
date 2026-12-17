"""Compute efficiency of GRPO teachers: tokens processed (prompts and answers, TRL's num_tokens) to reach a given
MATH test accuracy, from the snapshot evaluations (results/grpo_eval.jsonl) and the run logs (runs/grpo/*/log.jsonl).

For every config: the mean over seeds of test accuracy and of cumulative tokens at each evaluated step (step 0 is
the start model, at 0 tokens), then linear interpolation along that mean curve to find where it first reaches each
threshold. Only seeds evaluated at every step are used.
    python research/efficiency.py --configs proportional_base problem_kalman_base --thresholds 48 49 50
"""
import argparse
import glob
import json
import re
from collections import defaultdict

import numpy as np


def load_curves(configs, eval_path, start_accuracy):
    accuracy = defaultdict(lambda: defaultdict(dict))        # config -> step -> seed -> accuracy (%)
    for line in open(eval_path):
        record = json.loads(line)
        match = re.match(r"(?:grpo_)?(.+)_s(\d+)(?:_step(\d+))?$", record["name"])
        if match and match.group(1) in configs and record.get("split", "test") == "test":
            # The final model (no _step suffix) is placed at the run's last step below.
            accuracy[match.group(1)][int(match.group(3) or -1)][int(match.group(2))] = 100 * record["accuracy"]
    curves = {}
    for config in configs:
        tokens = defaultdict(dict)                            # step -> seed -> cumulative tokens
        last_step = {}                                        # seed -> last logged training step
        for log_path in glob.glob(f"runs/grpo/{config}_s*/log.jsonl"):
            seed = int(re.search(r"_s(\d+)/log.jsonl$", log_path).group(1))
            for line in open(log_path):
                record = json.loads(line)
                if record["type"] == "train" and "num_tokens" in record:
                    tokens[record["step"]][seed] = record["num_tokens"]
                    last_step[seed] = max(last_step.get(seed, 0), record["step"])
        for seed, final_accuracy in accuracy[config].pop(-1, {}).items():
            if seed in last_step:
                accuracy[config][last_step[seed]][seed] = final_accuracy
        # Seeds evaluated at every step (seeds still training or being evaluated are left out).
        steps = sorted(accuracy[config])
        all_seeds = set.union(*[set(by_seed) for by_seed in accuracy[config].values()]) if steps else set()
        seeds = {seed for seed in all_seeds if all(seed in accuracy[config][step] and seed in tokens[step] for step in steps)}
        points = [(0.0, start_accuracy)]
        for step in steps:
            if seeds:
                points.append((np.mean([tokens[step][seed] for seed in seeds]),
                               np.mean([accuracy[config][step][seed] for seed in seeds])))
        curves[config] = (np.array(points), len(seeds))
    return curves


def tokens_to_reach(points, threshold):
    """First crossing of `threshold` along the piecewise-linear curve (tokens, accuracy), or None."""
    for (tokens_before, accuracy_before), (tokens_after, accuracy_after) in zip(points[:-1], points[1:]):
        if accuracy_before < threshold <= accuracy_after:
            return tokens_before + (threshold - accuracy_before) / (accuracy_after - accuracy_before) * (tokens_after - tokens_before)
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--configs", nargs="+", required=True, help="the first config is the reference")
    parser.add_argument("--eval", default="results/grpo_eval.jsonl")
    parser.add_argument("--start_accuracy", type=float, default=26.24, help="accuracy of the start model (base: 26.24)")
    parser.add_argument("--thresholds", type=float, nargs="+", default=[48.0, 49.0, 50.0])
    args = parser.parse_args()
    curves = load_curves(args.configs, args.eval, args.start_accuracy)
    reference = args.configs[0]
    print(f"tokens (millions) to reach each MATH test accuracy; ratio to {reference} in brackets")
    print(f"{'config':32s} {'seeds':>5s} " + " ".join(f"{threshold:>14.1f}" for threshold in args.thresholds) + "   final (tokens, accuracy)")
    for config in args.configs:
        points, seeds = curves[config]
        cells = []
        for threshold in args.thresholds:
            tokens = tokens_to_reach(points, threshold)
            reference_tokens = tokens_to_reach(curves[reference][0], threshold)
            if tokens is None:
                cells.append(f"{'not reached':>14s}")
            elif reference_tokens is None:
                cells.append(f"{tokens / 1e6:>14.1f}")
            else:
                cells.append(f"{tokens / 1e6:>6.1f} [{tokens / reference_tokens:4.2f}]".rjust(14))
        print(f"{config:32s} {seeds:>5d} " + " ".join(cells) + f"   ({points[-1][0] / 1e6:.1f}M, {points[-1][1]:.2f})")


if __name__ == "__main__":
    main()
