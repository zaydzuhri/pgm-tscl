"""Figures for the A1 poster, drawn from the run logs. Each function returns SVG bytes (also written to
poster/figures/<name>.svg and .png for a quick look).

Sizes are in inches at the poster's scale (draw.io uses 100 px per inch on paper), so font sizes in points
are the printed sizes.
"""
import glob
import io
import json
import os
import sys

import matplotlib
import matplotlib.transforms
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "research"))
import plots   # noqa: E402  (SFT run lists and curves)

for path in glob.glob("/usr/share/fonts/truetype/lato/Lato-*.ttf"):
    font_manager.fontManager.addfont(path)
plt.rcParams.update({
    "font.family": "Lato", "font.size": 14.5, "axes.labelsize": 14.5, "xtick.labelsize": 13.5, "ytick.labelsize": 13.5,
    "legend.fontsize": 13, "svg.fonttype": "path", "axes.titlesize": 14.5,
})

SERIES = plots.SERIES                       # categorical slots in fixed order
PRIMARY_INK, SECONDARY_INK, GRID, AXIS = plots.PRIMARY_INK, plots.SECONDARY_INK, plots.GRID, plots.AXIS
BASELINE_INK = plots.BASELINE_INK           # ordinary SFT
LEVEL_RAMP = ["#b6d5f8", "#6aabf1", "#338ced", "#1b64be", "#0e3d7e"]   # MATH levels 1 (light) to 5 (dark)
# Section 2 of the poster (the reproduction) is teal: one teal for the bars, a light-to-dark teal ramp for the 9 tasks.
TEAL = "#139a7c"
TEAL_RAMP = ["#bfeadf", "#9adccb", "#74cdb6", "#4fbea1", "#2aae8c", "#139a7c", "#0b8268", "#066852", "#024b3b"]
EVAL_PATH = os.path.join(ROOT, "results/pgm_eval.jsonl")
FIGURE_DIR = os.path.join(ROOT, "poster/figures")


def style(axis):
    plots.style(axis)
    axis.tick_params(labelsize=13.5)


def finish(figure, name):
    """Save as SVG (returned, for embedding) and PNG (for a quick look)."""
    os.makedirs(FIGURE_DIR, exist_ok=True)
    buffer = io.BytesIO()
    # Transparent, so the plots sit on the poster's tinted panels without a white box.
    figure.savefig(buffer, format="svg", dpi=300, transparent=True)   # dpi applies to rasterized artists only
    figure.savefig(os.path.join(FIGURE_DIR, name + ".png"), dpi=150, transparent=True)
    plt.close(figure)
    svg = buffer.getvalue()
    open(os.path.join(FIGURE_DIR, name + ".svg"), "wb").write(svg)
    return svg


def read_log(run):
    return [json.loads(line) for line in open(os.path.join(ROOT, run, "log.jsonl"))]


# ----------------------------------------------------------------------------- reproduction (LSTM addition)
REPRODUCTION_TEACHERS = [   # config, label, rounds read off the paper's Figure 3 (None: not given)
    ("online_greedy_abs", "Online, ε-greedy", 5700),
    ("online_boltzmann_abs", "Online, Boltzmann", 6300),
    ("window_greedy_abs", "Window, ε-greedy", 7000),
    ("window_boltzmann_abs", "Window, Boltzmann", 7100),
    ("sampling_abs", "Sampling", 6500),
    ("combined", "Manual curriculum", None),
    ("uniform", "Uniform sampling", None),
]


def reproduction_solved(config):
    """Rounds to solve for each finished seed (None = hit the 20,000-round cap without solving)."""
    values = []
    for run in sorted(glob.glob(os.path.join(ROOT, f"reproduction/runs/{config}_s*"))):
        end = [record for record in read_log(os.path.relpath(run, ROOT)) if record["type"] == "end"]
        if end:
            values.append(end[-1]["solved_round"])
    return values


def figure_reproduction_rounds(width, height):
    figure, axis = plt.subplots(figsize=(width, height))
    style(axis)
    axis.grid(False, axis="y")
    cap = 20000
    for row, (config, label, paper) in enumerate(REPRODUCTION_TEACHERS):
        values = reproduction_solved(config)
        solved = [value for value in values if value is not None]
        is_teacher = paper is not None
        color = TEAL if is_teacher else BASELINE_INK
        if solved:
            axis.barh(row, np.mean(solved), height=0.62, color=color, alpha=0.85, linewidth=0)
            axis.scatter(solved, np.full(len(solved), row), s=26, color="white", edgecolors=PRIMARY_INK,
                         linewidths=1.2, zorder=3)
            right = max(solved + ([paper] if paper else []))
            axis.text(right + 350, row, f"{np.mean(solved):,.0f}", va="center", ha="left",
                      color=PRIMARY_INK, fontsize=13)
        else:
            axis.barh(row, cap, height=0.62, color="#e3e3e3", linewidth=0)
            axis.text(cap - 300, row, f"not solved in {cap:,} rounds", va="center", ha="right",
                      color=SECONDARY_INK, fontsize=13)
        if paper:
            axis.plot([paper, paper], [row - 0.36, row + 0.36], color=PRIMARY_INK, linewidth=2.2, zorder=4)
    axis.set_yticks(range(len(REPRODUCTION_TEACHERS)), [label for _, label, _ in REPRODUCTION_TEACHERS],
                    color=PRIMARY_INK, fontsize=14)
    axis.invert_yaxis()
    axis.set_xlim(0, cap)
    axis.set_xticks(range(0, cap + 1, 5000))
    axis.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda value, _: f"{value / 1000:.0f}k"))
    axis.set_xlabel("rounds to reach 99% validation accuracy", color=SECONDARY_INK)
    handles = [matplotlib.patches.Patch(color=TEAL, alpha=0.85, label="ours: mean"),
               matplotlib.lines.Line2D([], [], marker="o", linestyle="", markerfacecolor="white",
                                       markeredgecolor=PRIMARY_INK, label="ours: each seed"),
               matplotlib.lines.Line2D([], [], color=PRIMARY_INK, linewidth=2.2, label="paper (its Fig. 3)")]
    axis.legend(handles=handles, frameon=False, loc="upper right", fontsize=13, borderaxespad=0.2)
    figure.tight_layout(pad=0.3)
    return finish(figure, "reproduction_rounds")


def moving_average(values, window):
    cumulative = np.cumsum(np.insert(values, 0, 0.0, axis=0), axis=0)
    counts = np.minimum(np.arange(1, len(values) + 1), window)
    starts = np.arange(1, len(values) + 1) - counts
    return (cumulative[1:] - cumulative[starts]) / counts.reshape(-1, *([1] * (values.ndim - 1)))


def figure_reproduction_distribution(width, height, run="reproduction/runs/sampling_s0", window=150, max_round=7500):
    """The paper's Figure 4: the teacher's distribution over tasks (top) and per-task validation accuracy.
    The Sampling teacher's seed 0 looks closest to the paper's figure; its first 7,500 rounds are shown."""
    rounds = [record for record in read_log(run) if record["type"] == "round" and record["round"] <= max_round]
    steps = np.array([record["round"] for record in rounds])
    probs = moving_average(np.array([record["probs"] for record in rounds]), window)       # (T, 9)
    scores = np.array([record["scores"] for record in rounds])                              # (T, 9)
    figure, (top, bottom) = plt.subplots(2, 1, figsize=(width, height), sharex=True,
                                         gridspec_kw={"height_ratios": [1.15, 1]})
    for axis in (top, bottom):
        style(axis)
    top.stackplot(steps, probs.T, colors=TEAL_RAMP, linewidth=0, rasterized=True)   # dense: keep the SVG small
    top.set_ylim(0, 1)
    top.set_ylabel("task mix", color=SECONDARY_INK)
    top.grid(False)
    for task in range(9):
        bottom.plot(steps, scores[:, task], color=TEAL_RAMP[task], linewidth=1.6, rasterized=True)
    bottom.set_ylim(0, 1.02)
    bottom.set_ylabel("val. accuracy", color=SECONDARY_INK)
    bottom.set_xlabel("teacher round (40,960 training problems each)", color=SECONDARY_INK)
    bottom.set_xlim(0, steps[-1])
    # colour key: one row of swatches, light = 1 digit, dark = 9 digits
    for task in range(9):
        top.add_patch(matplotlib.patches.Rectangle((1.012, 0.06 + task * 0.1), 0.03, 0.085, color=TEAL_RAMP[task],
                                                   transform=top.transAxes, clip_on=False))
    top.text(1.05, 0.105, "1 digit", transform=top.transAxes, fontsize=12, va="center", color=SECONDARY_INK)
    top.text(1.05, 0.905, "9 digits", transform=top.transAxes, fontsize=12, va="center", color=SECONDARY_INK)
    figure.tight_layout(pad=0.3, h_pad=0.4)
    return finish(figure, "reproduction_distribution")


# ----------------------------------------------------------------------------- LLM SFT
# The teacher comparison: every TSCL teacher once, lr 2e-5 with 10% warmup, 3,000 steps, 1 seed each.
TEACHER_RUNS = [   # run, label, color
    ("runs/sft_s0", "ordinary SFT", BASELINE_INK),
    ("runs/tscl_online_s0", "Online, ε-greedy", SERIES[0]),
    ("runs/tscl_online_boltzmann_s0", "Online, Boltzmann", SERIES[1]),
    ("runs/tscl_window_s0", "Window, ε-greedy", SERIES[2]),
    ("runs/tscl_window_boltzmann_s0", "Window, Boltzmann", SERIES[3]),
    ("runs/tscl_sampling_s0", "Sampling", SERIES[4]),
]
FEATURED_TEACHER = "runs/tscl_window_boltzmann_s0"   # the run whose level mix is shown


def final_accuracy():
    """{run name: full MATH test accuracy (%)} from the evaluation files."""
    final = {}
    for path in [EVAL_PATH, os.path.join(ROOT, "results/old_runs_eval.jsonl")]:
        for line in open(path):
            record = json.loads(line)
            final.setdefault(record["name"], 100 * record["accuracy"])
    return final


def test_curve(run):
    evals = [record for record in read_log(run) if record["type"] == "eval"]
    return [record["step"] for record in evals], [100 * record["test_acc"] for record in evals]


def figure_teacher_comparison(width, height):
    """Left: MATH-500 accuracy during training for every teacher. Right: final accuracy on the full MATH test,
    which also serves as the colour key."""
    final = final_accuracy()
    figure, (left, right) = plt.subplots(1, 2, figsize=(width, height), gridspec_kw={"width_ratios": [2.7, 1]})
    style(left)
    for run, label, color in TEACHER_RUNS:
        steps, accuracy = test_curve(run)
        left.plot(steps, accuracy, color=color, linewidth=2.6 if label == "ordinary SFT" else 2,
                  zorder=3 if label == "ordinary SFT" else 2)
    left.set_xlim(0, 3000)
    left.set_ylim(25, 45)
    left.set_yticks([25, 30, 35, 40, 45])
    left.set_xlabel("training step", color=SECONDARY_INK)
    left.set_ylabel("MATH-500 accuracy (%)", color=SECONDARY_INK)
    style(right)
    right.grid(False, axis="y")
    for row, (run, label, color) in enumerate(TEACHER_RUNS):
        value = final[os.path.basename(run)]
        right.scatter([value], [row], s=120, color=color, edgecolors="white", linewidths=1.5, zorder=3)
        right.text(1.03, row, f"{value:.1f}", va="center", ha="left", color=PRIMARY_INK, fontsize=14,
                   transform=matplotlib.transforms.blended_transform_factory(right.transAxes, right.transData))
    sft = final[os.path.basename(TEACHER_RUNS[0][0])]
    right.axvline(sft, color=BASELINE_INK, linewidth=1.2, linestyle=(0, (3, 3)), zorder=1)
    right.set_yticks(range(len(TEACHER_RUNS)), [label for _, label, _ in TEACHER_RUNS], color=PRIMARY_INK,
                     fontsize=14)
    right.set_ylim(len(TEACHER_RUNS) - 0.5, -0.5)
    right.set_xlim(38, 42)
    right.set_xticks([38, 40, 42])
    right.set_xlabel("full MATH test (%)", color=SECONDARY_INK)
    figure.tight_layout(pad=0.3, w_pad=1.2, rect=(0, 0, 0.95, 1))   # room for the numbers on the right
    return finish(figure, "teacher_comparison")


def figure_teacher_view(width, height, run=FEATURED_TEACHER):
    """What one teacher chooses (top: its mix of levels, changed every 50 steps) and what it sees (bottom:
    accuracy on 32 validation problems per level)."""
    records = read_log(run)
    train = [record for record in records if record["type"] == "train" and "probs" in record]
    steps = np.array([0] + [record["step"] for record in train])
    probs = np.array([train[0]["probs"]] + [record["probs"] for record in train])        # (T, 5)
    rounds = [record for record in records if record["type"] == "round"]
    round_steps = np.array([record["step"] for record in rounds])
    scores = 100 * np.array([record["scores"] for record in rounds])                    # (R, 5)
    figure, (top, bottom) = plt.subplots(2, 1, figsize=(width, height), sharex=True)
    for axis in (top, bottom):
        style(axis)
    top.grid(False)
    top.stackplot(steps, probs.T, colors=LEVEL_RAMP, step="post", linewidth=0,
                  labels=[f"level {level}" for level in range(1, 6)])
    top.set_ylim(0, 1)
    top.set_yticks([0, 0.5, 1], ["0", "0.5", "1"])
    top.set_ylabel("share of\neach level", color=SECONDARY_INK)
    for level in range(5):
        bottom.plot(round_steps, scores[:, level], color=LEVEL_RAMP[level], linewidth=2)
    bottom.set_ylim(0, 100)
    bottom.set_xlim(0, 3000)
    bottom.set_ylabel("validation\naccuracy (%)", color=SECONDARY_INK)
    bottom.set_xlabel("training step", color=SECONDARY_INK)
    handles, labels = top.get_legend_handles_labels()
    figure.legend(handles[::-1], labels[::-1], frameon=False, loc="center right", fontsize=14, handlelength=1.0,
                  borderaxespad=0.1)
    figure.tight_layout(pad=0.3, h_pad=0.6, rect=(0, 0, 0.87, 1))
    return finish(figure, "teacher_view")


def figure_algebra(width, height):
    """Algebra only (training data and test problems), 1 seed each."""
    figure, axis = plt.subplots(figsize=(width, height))
    style(axis)
    final = final_accuracy()
    for run, label, color in [("runs/sft_qwen_dart_math_algebra_3000", "ordinary SFT", BASELINE_INK),
                              ("runs/tscl_window_qwen_dart_math_algebra_3000", "TSCL Window, Boltzmann", SERIES[3])]:
        steps, accuracy = test_curve(run)
        axis.plot(steps, accuracy, color=color, linewidth=2.2, label=label)
    axis.set_xlim(0, 3000)
    axis.set_ylim(35, 70)
    axis.set_xlabel("training step", color=SECONDARY_INK)
    axis.set_ylabel("Algebra accuracy (%)", color=SECONDARY_INK)
    axis.legend(frameon=False, loc="lower right", labelcolor=PRIMARY_INK, handlelength=1.6, fontsize=14)
    figure.tight_layout(pad=0.3)
    return finish(figure, "algebra")


# Section 4: the final full-MATH-test accuracy of every ablation, in blocks that share an ordinary-SFT reference.
ABLATION_GROUPS = [   # header, blocks; a block is a list of (label, runs), its first row is the reference
    ("Fixed mixes of levels, 1,000 steps", [[
        ("ordinary SFT", ["sft_proportional_s0", "sft_proportional_s1"]),
        ("easy levels only (1-2)", ["fixed_easy_s0", "fixed_easy_s1"]),
        ("uniform over levels", ["uniform_s0", "uniform_s1"]),
        ("hard levels only (4-5)", ["fixed_hard_s0", "fixed_hard_s1"]),
    ]]),
    ("TSCL Online, 3,000 steps", [[
        ("ordinary SFT", plots.SFT_RUNS["sft"]),
        ("TSCL, every 50 steps", plots.SFT_RUNS["every50"]),
        ("every 10 steps (1 seed)", plots.SFT_RUNS["every10"][:1]),     # seeds 1-2 were cancelled
        ("every 100 steps", plots.SFT_RUNS["every100"]),
        ("every 200 steps", plots.SFT_RUNS["every200"]),
        ("7 subjects as tasks", plots.SFT_RUNS["subject"]),
        ("accuracy + loss as score", plots.SFT_RUNS["accuracy_and_loss"]),
    ]]),
    ("Larger batches, 3,000 steps", [
        [("SFT, batch 64", plots.SFT_RUNS["sft_bs64"]), ("TSCL, batch 64", plots.SFT_RUNS["tscl_bs64"])],
        [("SFT, batch 128", plots.SFT_RUNS["sft_bs128"]), ("TSCL, batch 128", plots.SFT_RUNS["tscl_bs128"])],
    ]),
]


def figure_ablation_summary(width, height):
    final = final_accuracy()
    figure, axis = plt.subplots(figsize=(width, height))
    style(axis)
    axis.grid(False, axis="y")
    row, ticks, tick_labels, tick_colors = 0, [], [], []
    header_transform = matplotlib.transforms.blended_transform_factory(figure.transFigure, axis.transData)
    for header, blocks in ABLATION_GROUPS:
        axis.text(0.01, row, header, va="center", ha="left", color=PRIMARY_INK, fontsize=16, fontweight="bold",
                  transform=header_transform)
        row += 1
        for block in blocks:
            first_row, reference = row, None
            for position, (label, runs) in enumerate(block):
                values = [final[os.path.basename(run)] for run in runs if os.path.basename(run) in final]
                is_reference = position == 0
                color = BASELINE_INK if is_reference or header.startswith("Fixed") else SERIES[1]
                if values:
                    mean = np.mean(values)
                    reference = mean if is_reference else reference
                    if len(values) > 1:
                        axis.scatter(values, np.full(len(values), row), s=26, color=color, alpha=0.45,
                                     linewidths=0, zorder=2)
                    axis.scatter([mean], [row], s=110, color=color, edgecolors="white", linewidths=1.5, zorder=3)
                    if len(values) < len(runs):
                        label = f"{label} ({len(values)} of {len(runs)} seeds)"
                    axis.text(max(values) + 0.12, row, f"{mean:.1f}", va="center", ha="left",
                              color=PRIMARY_INK, fontsize=15)
                else:
                    axis.text(38.1 + 2.0, row, "still training", va="center", ha="left", color=SECONDARY_INK,
                              fontsize=13.5, style="italic")
                ticks.append(row)
                tick_labels.append(label)
                tick_colors.append(PRIMARY_INK if is_reference else SECONDARY_INK)
                row += 1
            if reference is not None:   # the block's ordinary-SFT mean, as a dashed line over its rows
                axis.plot([reference, reference], [first_row - 0.4, row - 0.6], color=BASELINE_INK, linewidth=1.2,
                          linestyle=(0, (3, 3)), zorder=1)
        row += 0.4
    axis.set_yticks(ticks, tick_labels, fontsize=15.5)
    for tick, color in zip(axis.get_yticklabels(), tick_colors):
        tick.set_color(color)
    axis.tick_params(axis="y", length=0)
    axis.set_ylim(row - 0.9, -0.6)
    axis.set_xlim(38, 45.4)
    axis.set_xticks([38, 40, 42, 44])
    axis.set_xlabel("full MATH test accuracy (%)", color=SECONDARY_INK)
    figure.tight_layout(pad=0.3)
    return finish(figure, "ablation_summary")


# Sizes in inches: 8.7 in wide for the poster's wide middle columns, 6.5 in for the outer ones.
FIGURE_SIZES = {
    "reproduction_rounds": (8.7, 3.9),
    "reproduction_distribution": (8.7, 5.5),
    "teacher_comparison": (8.7, 4.1),
    "teacher_view": (8.7, 4.9),
    "algebra": (8.7, 2.9),
    "ablation_summary": (6.5, 6.8),
}
FIGURE_FUNCTIONS = {
    "reproduction_rounds": figure_reproduction_rounds,
    "reproduction_distribution": figure_reproduction_distribution,
    "teacher_comparison": figure_teacher_comparison,
    "teacher_view": figure_teacher_view,
    "algebra": figure_algebra,
    "ablation_summary": figure_ablation_summary,
}


def all_figures(only=None):
    """{name: (svg bytes, width in inches, height in inches)} for all figures, or only the named ones."""
    return {name: (FIGURE_FUNCTIONS[name](*size), *size) for name, size in FIGURE_SIZES.items()
            if only is None or name in only}


if __name__ == "__main__":
    for name in all_figures():
        print("wrote", name)
