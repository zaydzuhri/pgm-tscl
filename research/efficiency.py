"""Compute efficiency of GRPO teachers: tokens processed (prompts and answers, TRL's num_tokens) to reach a given
MATH test accuracy, from the snapshot evaluations (results/grpo_eval.jsonl) and the run logs (runs/grpo/*/log.jsonl).

First table: for every config, the mean over seeds of test accuracy and of cumulative tokens at each evaluated
step (step 0 is the start model, at 0 tokens), then linear interpolation along that mean curve to find where it
first reaches each threshold. Only seeds evaluated at every step are used.

Threshold crossings of a mean curve move a lot with seed noise (about 0.5 points per snapshot). The second table
uses every snapshot of every seed instead: the reference config's accuracy is fitted as a quadratic g in log
tokens, and every other config's curve is modeled as the same curve shifted along the token axis,
    accuracy = g(log tokens - log r) + noise,
so r is the ratio of tokens it needs to reach any accuracy (r < 1: more efficient). r is fitted by least squares;
the 95% interval comes from resampling seeds, within the config and within the reference (bootstrap). Snapshots
before `--fit_from_step` are left out: the first 50 steps are fast format learning, where every config looks
the same.
    python research/efficiency.py --configs proportional_base problem_kalman_base --thresholds 48 49 50
"""
import argparse
import glob
import json
import re
from collections import defaultdict

import numpy as np


def load_runs(configs, eval_path):
    """Test accuracy (%) and cumulative tokens of every evaluated snapshot. Returns, per config, a dict
    seed -> array of (step, tokens, accuracy) rows, for the seeds evaluated at every evaluated step."""
    accuracy = defaultdict(lambda: defaultdict(dict))        # config -> step -> seed -> accuracy (%)
    for line in open(eval_path):
        record = json.loads(line)
        match = re.match(r"(?:grpo_)?(.+)_s(\d+)(?:_step(\d+))?$", record["name"])
        if match and match.group(1) in configs and record.get("split", "test") == "test":
            # The final model (no _step suffix) is placed at the run's last step below.
            accuracy[match.group(1)][int(match.group(3) or -1)][int(match.group(2))] = 100 * record["accuracy"]
    runs = {}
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
        steps = sorted(accuracy[config])
        all_seeds = set().union(*[set(by_seed) for by_seed in accuracy[config].values()])
        runs[config] = {seed: np.array([(step, tokens[step][seed], accuracy[config][step][seed]) for step in steps])
                        for seed in sorted(all_seeds)
                        if all(seed in accuracy[config][step] and seed in tokens[step] for step in steps)}
    return runs


def mean_curve(by_seed, start_accuracy):
    """Mean (tokens, accuracy) over seeds at each step, starting from (0, start_accuracy)."""
    points = [(0.0, start_accuracy)]
    if by_seed:
        rows = np.mean(np.stack(list(by_seed.values())), axis=0)          # (steps, 3)
        points += [(tokens, accuracy) for _, tokens, accuracy in rows]
    return np.array(points)


def tokens_to_reach(points, threshold):
    """First crossing of `threshold` along the piecewise-linear curve (tokens, accuracy), or None."""
    for (tokens_before, accuracy_before), (tokens_after, accuracy_after) in zip(points[:-1], points[1:]):
        if accuracy_before < threshold <= accuracy_after:
            return tokens_before + (threshold - accuracy_before) / (accuracy_after - accuracy_before) * (tokens_after - tokens_before)
    return None


def snapshots(by_seed, seeds, from_step):
    """(log tokens, accuracy) rows of the given seeds' snapshots from `from_step` on."""
    rows = np.concatenate([by_seed[seed] for seed in seeds])                        # (snapshots, 3)
    rows = rows[rows[:, 0] >= from_step]
    return np.stack([np.log(rows[:, 1]), rows[:, 2]], axis=1)


def fit_token_ratio(reference_points, points):
    """Least-squares r for accuracy = g(log tokens - log r), with g the quadratic fitted to reference_points
    (both arrays of (log tokens, accuracy) rows)."""
    coefficients = np.polyfit(reference_points[:, 0], reference_points[:, 1], 2)
    shifts = np.linspace(-1.5, 1.5, 3001)                                          # log r on a grid (r from 0.22 to 4.5)
    errors = [np.sum((points[:, 1] - np.polyval(coefficients, points[:, 0] - shift)) ** 2) for shift in shifts]
    return float(np.exp(shifts[int(np.argmin(errors))]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--configs", nargs="+", required=True, help="the first config is the reference")
    parser.add_argument("--eval", default="results/grpo_eval.jsonl")
    parser.add_argument("--start_accuracy", type=float, default=26.24, help="accuracy of the start model (base: 26.24)")
    parser.add_argument("--thresholds", type=float, nargs="+", default=[48.0, 49.0, 50.0])
    parser.add_argument("--fit_from_step", type=int, default=50)
    parser.add_argument("--bootstrap", type=int, default=1000)
    args = parser.parse_args()
    runs = load_runs(args.configs, args.eval)
    reference = args.configs[0]
    curves = {config: mean_curve(runs[config], args.start_accuracy) for config in args.configs}

    print(f"tokens (millions) to reach each MATH test accuracy; ratio to {reference} in brackets")
    print(f"{'config':32s} {'seeds':>5s} " + " ".join(f"{threshold:>14.1f}" for threshold in args.thresholds) + "   final (tokens, accuracy)")
    for config in args.configs:
        points = curves[config]
        cells = []
        for threshold in args.thresholds:
            tokens = tokens_to_reach(points, threshold)
            reference_tokens = tokens_to_reach(curves[reference], threshold)
            if tokens is None:
                cells.append(f"{'not reached':>14s}")
            elif reference_tokens is None:
                cells.append(f"{tokens / 1e6:>14.1f}")
            else:
                cells.append(f"{tokens / 1e6:>6.1f} [{tokens / reference_tokens:4.2f}]".rjust(14))
        print(f"{config:32s} {len(runs[config]):>5d} " + " ".join(cells) + f"   ({points[-1][0] / 1e6:.1f}M, {points[-1][1]:.2f})")

    print(f"\ntoken ratio r to {reference} from the curve-shift fit (snapshots from step {args.fit_from_step} on), "
          f"with a 95% bootstrap interval over seeds")
    random_generator = np.random.default_rng(0)
    reference_seeds = list(runs[reference])
    for config in args.configs[1:]:
        seeds = list(runs[config])
        if not seeds or not reference_seeds:
            print(f"{config:32s} no complete seeds")
            continue
        ratio = fit_token_ratio(snapshots(runs[reference], reference_seeds, args.fit_from_step),
                                snapshots(runs[config], seeds, args.fit_from_step))
        bootstrap = [fit_token_ratio(snapshots(runs[reference], random_generator.choice(reference_seeds, len(reference_seeds)), args.fit_from_step),
                                     snapshots(runs[config], random_generator.choice(seeds, len(seeds)), args.fit_from_step))
                     for _ in range(args.bootstrap)]
        low, high = np.percentile(bootstrap, [2.5, 97.5])
        caveat = "  (1 seed: the interval only covers the reference's seed noise)" if len(seeds) == 1 else ""
        print(f"{config:32s} seeds {len(seeds)}  r = {ratio:.2f}  [{low:.2f}, {high:.2f}]{caveat}")


if __name__ == "__main__":
    main()
