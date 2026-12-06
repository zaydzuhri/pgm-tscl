"""Figures for the TSCL addition reproduction, read from runs/*/log.jsonl.

    uv run python plot.py                                          # all figures -> figures/
    uv run python plot.py --figure4_runs runs/sampling_s1 runs/window_boltzmann_abs_s0

  figures/figure3.png        rounds until validation accuracy > 99%, per teacher (mean and std over seeds),
                             next to the values read off the paper's Figure 3
  figures/figure4_<run>.png  task distribution over time for one run (the paper's Figure 4), with the
                             per-task validation accuracy underneath. The teachers put ~91% of a round
                             on one task, so the distribution is averaged over a window of rounds, which
                             shows the share of problems each task got over time.
  figures/curves.png         overall validation accuracy against rounds, every run
It also prints the Figure 3 numbers as a markdown table.
"""
import argparse
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Bars of the paper's Figure 3, in its order: (config name, label, value read off the figure in epochs).
# The paper's values are approximate (read by eye from the bar heights); 20,000 means not solved within the cap.
FIGURE3_BARS = [
    ("uniform", "Curriculum uniform", 20000),
    ("combined", "Curriculum combined", 14700),
    ("online_greedy", "Online ε-greedy", 14000),
    ("online_greedy_abs", "Online ε-greedy (abs)", 5700),
    ("online_boltzmann", "Online Boltzmann", 14300),
    ("online_boltzmann_abs", "Online Boltzmann (abs)", 6300),
    ("naive_greedy", "Naive ε-greedy", 20000),
    ("naive_greedy_abs", "Naive ε-greedy (abs)", 20000),
    ("naive_boltzmann", "Naive Boltzmann", 20000),
    ("naive_boltzmann_abs", "Naive Boltzmann (abs)", 20000),
    ("window_greedy", "Window ε-greedy", 15900),
    ("window_greedy_abs", "Window ε-greedy (abs)", 7000),
    ("window_boltzmann", "Window Boltzmann", 13000),
    ("window_boltzmann_abs", "Window Boltzmann (abs)", 7100),
    ("sampling", "Sampling", 7200),
    ("sampling_abs", "Sampling (abs)", 6500),
]


def load_run(run_dir):
    """Returns (config dict, list of "round" records, the "end" record or None if the run has not finished)."""
    with open(os.path.join(run_dir, "config.json")) as config_file:
        config = json.load(config_file)
    rounds, end = [], None
    with open(os.path.join(run_dir, "log.jsonl")) as log_file:
        for line in log_file:
            try:
                record = json.loads(line)
            except json.JSONDecodeError:   # a run still writing its last line
                continue
            if record["type"] == "round":
                rounds.append(record)
            elif record["type"] == "end":
                end = record
    return config, rounds, end


def config_name(run_dir):
    """runs/sampling_abs_s2 -> sampling_abs"""
    return os.path.basename(os.path.normpath(run_dir)).rsplit("_s", 1)[0]


def moving_average(values, window):
    """Trailing mean over the last `window` rows (fewer at the start).  values: (T, ...) -> (T, ...)."""
    cumulative = np.cumsum(np.insert(values, 0, 0.0, axis=0), axis=0)
    counts = np.minimum(np.arange(1, len(values) + 1), window)
    starts = np.arange(1, len(values) + 1) - counts
    return (cumulative[1:] - cumulative[starts]) / counts.reshape(-1, *([1] * (values.ndim - 1)))


def plot_figure4(run_dir, out_path, window, verbose=True, max_round=None):
    config, rounds, _ = load_run(run_dir)
    rounds = rounds[1:]   # round 0 is o_0, measured before training; it has no action of its own
    if max_round:
        rounds = [record for record in rounds if record["round"] <= max_round]
    epochs = np.array([record["round"] for record in rounds])                 # (T,)
    probs = moving_average(np.array([record["probs"] for record in rounds]), window)    # (T, N)
    scores = moving_average(np.array([record["scores"] for record in rounds]), 10)      # (T, N)
    num_tasks = probs.shape[1]
    colors = plt.cm.viridis(np.linspace(0, 0.95, num_tasks))
    labels = [f"{digits}-digit" for digits in range(1, num_tasks + 1)]

    figure, (top, bottom) = plt.subplots(2, 1, figsize=(8, 6.5), sharex=True,
                                         gridspec_kw={"height_ratios": [1.3, 1]})
    top.stackplot(epochs, probs.T, colors=colors, labels=labels, linewidth=0)
    top.set_ylim(0, 1)
    top.set_xlim(epochs[0], epochs[-1])
    top.set_ylabel("Probability")
    top.set_title(f"Task distribution, {config_name(run_dir)} teacher, seed {config['seed']} "
                  f"({window}-round moving average)", fontsize=10)
    handles, legend_labels = top.get_legend_handles_labels()
    top.legend(handles[::-1], legend_labels[::-1], loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False)
    for task in range(num_tasks):
        bottom.plot(epochs, scores[:, task], color=colors[task], linewidth=1.2)
    bottom.set_ylim(0, 1.02)
    bottom.set_ylabel("Validation accuracy")
    bottom.set_xlabel("Epoch (round of 40,960 problems)")
    solved = [record["round"] for record in rounds if record["val_acc"] > config["target_accuracy"]]
    if solved:
        for axis in (top, bottom):
            axis.axvline(solved[0], color="black", linewidth=0.8, linestyle="--")
        bottom.text(solved[0], 0.04, f" all tasks > 99%\n at epoch {solved[0]}", fontsize=8, ha="right")
    figure.tight_layout()
    figure.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(figure)
    if verbose:
        print(f"wrote {out_path}")


def solved_rounds_by_config(run_dirs):
    """{config name: [rounds to solve per finished seed]}. A run that hit the cap without solving counts as
    the cap, as in the paper's figure. Unfinished runs are left out."""
    results = {}
    for run_dir in run_dirs:
        config, rounds, end = load_run(run_dir)
        if end is None:
            continue
        cap = config["total_train_steps"] // config["teacher_every"]
        results.setdefault(config_name(run_dir), []).append(end["solved_round"] or cap)
    return results


def plot_figure3(run_dirs, out_path):
    results = solved_rounds_by_config(run_dirs)
    bars = [bar for bar in FIGURE3_BARS if bar[0] in results]
    if not bars:
        print("no finished runs for figure 3")
        return
    positions = np.arange(len(bars))
    means = [np.mean(results[name]) for name, _, _ in bars]
    stds = [np.std(results[name]) for name, _, _ in bars]
    figure, axis = plt.subplots(figsize=(max(5, 0.55 * len(bars) + 2), 4.5))
    axis.bar(positions - 0.2, means, width=0.4, yerr=stds, capsize=2, color="#4C72B0", label="This reproduction (mean ± std)")
    axis.bar(positions + 0.2, [paper for _, _, paper in bars], width=0.4, color="#BBBBBB", label="Paper, Figure 3 (approx.)")
    for position, (name, _, _) in zip(positions, bars):
        axis.scatter([position - 0.2] * len(results[name]), results[name], color="black", s=8, zorder=3)
    axis.set_xticks(positions)
    axis.set_xticklabels([label for _, label, _ in bars], rotation=60, ha="right")
    axis.set_ylabel("Epochs until validation accuracy > 99%")
    axis.set_title("9-digit 1D addition, lower is better (dots: individual seeds; 20,000 = not solved)", fontsize=10)
    axis.legend(frameon=False, fontsize=8)
    figure.tight_layout()
    figure.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(figure)
    print(f"wrote {out_path}")

    print("\n| Teacher | Paper (approx.) | This reproduction, per seed | Mean |")
    print("| --- | --- | --- | --- |")
    for name, label, paper in bars:
        per_seed = ", ".join(str(value) for value in results[name])
        print(f"| {label} | {paper:,} | {per_seed} | {np.mean(results[name]):,.0f} |")


def plot_curves(run_dirs, out_path):
    figure, axis = plt.subplots(figsize=(8, 4.5))
    names = [name for name, _, _ in FIGURE3_BARS]
    run_dirs = sorted(run_dirs, key=lambda run_dir: names.index(config_name(run_dir)) if config_name(run_dir) in names else 99)
    colors = {name: plt.cm.tab20(index % 20) for index, name in enumerate(names)}
    labelled = set()
    for run_dir in run_dirs:
        _, rounds, _ = load_run(run_dir)
        name = config_name(run_dir)
        axis.plot([record["round"] for record in rounds], [record["val_acc"] for record in rounds],
                  color=colors.get(name, "grey"), linewidth=0.8, label=None if name in labelled else name)
        labelled.add(name)
    axis.axhline(0.99, color="black", linewidth=0.6, linestyle="--")
    axis.set_xlabel("Epoch (round of 40,960 problems)")
    axis.set_ylabel("Validation accuracy, all tasks")
    axis.legend(frameon=False, fontsize=7, loc="center left", bbox_to_anchor=(1.01, 0.5))
    figure.tight_layout()
    figure.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(figure)
    print(f"wrote {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", default="runs")
    parser.add_argument("--out", default="figures")
    parser.add_argument("--figure4_runs", nargs="*", default=None,
                        help="runs to draw Figure 4 for (default: every seed-0 run of a TSCL teacher)")
    parser.add_argument("--window", type=int, default=100, help="moving-average window (rounds) for figure 4")
    parser.add_argument("--max_round", type=int, default=None, help="cut figure 4 off at this round (epoch)")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    run_dirs = sorted(os.path.dirname(path) for path in glob.glob(os.path.join(args.runs, "*", "log.jsonl")))
    figure4_runs = args.figure4_runs
    if figure4_runs is None:
        figure4_runs = [run_dir for run_dir in run_dirs if run_dir.endswith("_s0")
                        and config_name(run_dir) not in ("uniform", "combined")]
    for run_dir in figure4_runs:
        name = os.path.basename(os.path.normpath(run_dir))
        plot_figure4(run_dir, os.path.join(args.out, f"figure4_{name}.png"), args.window, max_round=args.max_round)
    plot_figure3(run_dirs, os.path.join(args.out, "figure3.png"))
    plot_curves(run_dirs, os.path.join(args.out, "curves.png"))


if __name__ == "__main__":
    main()
