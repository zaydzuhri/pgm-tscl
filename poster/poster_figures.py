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
# Alternative: one distinct colour per level, from the poster's own hues (amber, teal, purple, orange, blue), at
# lightness steps chosen so that every pair stays distinct, also under protanopia, deuteranopia and tritanopia
# (smallest pairwise OKLab distance x100: 12.3). Light to dark from level 1 to level 5.
LEVEL_COLORS = ["#f2a600", "#2fb394", "#9b6fd0", "#cf541f", "#174e96"]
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
REPRODUCTION_TEACHERS = [   # config, label, rounds read off the paper's Figure 3 (None: not solved in 20,000)
    ("online_greedy_abs", "Online, ε-greedy", 5700),
    ("online_boltzmann_abs", "Online, Boltzmann", 6300),
    ("window_greedy_abs", "Window, ε-greedy", 7000),
    ("window_boltzmann_abs", "Window, Boltzmann", 7100),
    ("sampling_abs", "Sampling", 6500),
    ("combined", "Manual curriculum", 14700),
    ("uniform", "Uniform sampling", None),
]
BASELINE_CONFIGS = {"combined", "uniform"}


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
        color = BASELINE_INK if config in BASELINE_CONFIGS else TEAL
        if solved:
            axis.barh(row, np.mean(solved), height=0.62, color=color, alpha=0.85, linewidth=0)
            axis.scatter(solved, np.full(len(solved), row), s=26, color="white", edgecolors=PRIMARY_INK,
                         linewidths=1.2, zorder=3)
            right = max(solved + ([paper] if paper else []))
            axis.text(right + 350, row, f"{np.mean(solved):,.0f}", va="center", ha="left",
                      color=PRIMARY_INK, fontsize=13)
        else:
            axis.barh(row, cap, height=0.62, color="#e3e3e3", linewidth=0)
            note = f"not solved in {cap:,} rounds ({len(values)} seed{'s' if len(values) > 1 else ''})"
            if paper is None:
                note += ", as in the paper"
            axis.text(300, row, note, va="center", ha="left", color=SECONDARY_INK, fontsize=13)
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


# One colour per addition task (1 to 9 digits), from the same poster hues as LEVEL_COLORS (it contains all five of
# them): light to dark from 1 digit to 9 digits, and neighbouring tasks (in the stack and in time) distinct, also
# under protanopia, deuteranopia and tritanopia (smallest adjacent OKLab distance x100: 11.4).
TASK_COLORS = ["#f8d06a", "#9cc6f5", "#f2a600", "#c3a6e6", "#ef7a3c", "#2fb394", "#9b6fd0", "#cf541f", "#174e96"]
STACK_ALPHA = 0.85   # the stacked areas a little softer than the lines


def figure_reproduction_distribution(width, height, run="reproduction/runs/sampling_s0", window=150, max_round=7500,
                                     colors=TASK_COLORS, name="reproduction_distribution", stack_alpha=STACK_ALPHA):
    """The paper's Figure 4: the teacher's distribution over tasks (top) and per-task validation accuracy.
    The Sampling teacher's seed 0 looks closest to the paper's figure; its first 7,500 rounds are shown.
    colors: one per task; with the teal ramp the key labels only its ends, otherwise every swatch."""
    rounds = [record for record in read_log(run) if record["type"] == "round" and record["round"] <= max_round]
    steps = np.array([record["round"] for record in rounds])
    probs = moving_average(np.array([record["probs"] for record in rounds]), window)       # (T, 9)
    scores = np.array([record["scores"] for record in rounds])                              # (T, 9)
    figure, (top, bottom) = plt.subplots(2, 1, figsize=(width, height), sharex=True,
                                         gridspec_kw={"height_ratios": [1.15, 1]})
    for axis in (top, bottom):
        style(axis)
    top.stackplot(steps, probs.T, colors=colors, linewidth=0, rasterized=True,   # dense: keep the SVG small
                  alpha=stack_alpha)
    top.set_ylim(0, 1)
    top.set_yticks([0, 0.5, 1], ["0", "0.5", "1"])
    top.set_ylabel("share of\neach task", color=SECONDARY_INK)
    top.grid(False)
    for task in range(9):
        bottom.plot(steps, scores[:, task], color=colors[task], linewidth=1.6, rasterized=True)
    bottom.set_ylim(0, 1.02)
    bottom.set_yticks([0, 0.5, 1], ["0", "0.5", "1"])
    bottom.set_ylabel("validation\naccuracy", color=SECONDARY_INK)
    bottom.set_xlabel("teacher round (40,960 training problems each)", color=SECONDARY_INK)
    bottom.set_xlim(0, steps[-1])
    # colour key: a column of swatches, 1 digit at the bottom (like the stack) and 9 digits at the top
    for task in range(9):
        top.add_patch(matplotlib.patches.Rectangle((1.012, 0.06 + task * 0.1), 0.03, 0.085, color=colors[task],
                                                   alpha=stack_alpha, transform=top.transAxes, clip_on=False))
    if colors is TEAL_RAMP:
        top.text(1.05, 0.105, "1 digit", transform=top.transAxes, fontsize=12, va="center", color=SECONDARY_INK)
        top.text(1.05, 0.905, "9 digits", transform=top.transAxes, fontsize=12, va="center", color=SECONDARY_INK)
    else:
        for task in range(9):
            top.text(1.05, 0.105 + task * 0.1, f"{task + 1}", transform=top.transAxes, fontsize=12, va="center",
                     color=PRIMARY_INK)
        top.text(1.012, 1.02, "digits", transform=top.transAxes, fontsize=12, va="bottom", color=SECONDARY_INK)
    figure.tight_layout(pad=0.3, h_pad=0.4)
    return finish(figure, name)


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
    """MATH-500 accuracy during training for every teacher, full width; the legend (above the plot) gives each
    run's final full-MATH-test accuracy."""
    final = final_accuracy()
    figure, (axis, strip) = plt.subplots(2, 1, figsize=(width, height), gridspec_kw={"height_ratios": [5, 0.8]})
    style(axis)
    for run, label, color in TEACHER_RUNS:
        steps, accuracy = test_curve(run)
        is_baseline = label == "ordinary SFT"
        axis.plot(steps, accuracy, color=color, linewidth=2.8 if is_baseline else 2.1, zorder=3 if is_baseline else 2,
                  label=label)
    axis.set_xlim(0, 3000)
    axis.set_ylim(25, 45)
    axis.set_yticks([25, 30, 35, 40, 45])
    axis.set_xlabel("training step", color=SECONDARY_INK)
    axis.set_ylabel("MATH-500 accuracy (%)", color=SECONDARY_INK)
    axis.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0, 1, 0.1), mode="expand", ncol=3,
                labelcolor=PRIMARY_INK, handlelength=1.2, handletextpad=0.5, fontsize=14, borderaxespad=0.2)
    # the strip: one dot per run at its full-MATH-test accuracy; runs with the same value are stacked
    style(strip)
    strip.grid(False, axis="y")
    strip.spines["left"].set_visible(False)
    strip.set_yticks([])
    sft = final[os.path.basename(TEACHER_RUNS[0][0])]
    error = 100 * np.sqrt(sft / 100 * (1 - sft / 100) / 5000)       # one standard error of the 5,000-problem test
    strip.axvspan(sft - error, sft + error, color=BASELINE_INK, alpha=0.12, linewidth=0)
    values = [round(final[os.path.basename(run)], 1) for run, _, _ in TEACHER_RUNS]
    for value in sorted(set(values)):
        rows = [index for index, other in enumerate(values) if other == value]
        for position, index in enumerate(rows):                       # equal values: dots side by side
            shift = 0.075 * (position - (len(rows) - 1) / 2)
            strip.scatter([value + shift], [0], s=110, color=TEACHER_RUNS[index][2], edgecolors="white",
                          linewidths=1.4, zorder=3)
        strip.text(value, 0.62, f"{value:.1f}", va="center", ha="center", color=PRIMARY_INK, fontsize=13.5)
    strip.set_ylim(-0.45, 1.0)
    strip.set_xlim(38.5, 42)
    strip.set_xticks([39, 40, 41, 42])
    strip.set_xlabel("full MATH test accuracy at step 3,000 (%)", color=SECONDARY_INK)
    figure.tight_layout(pad=0.3, h_pad=0.4)
    return finish(figure, "teacher_comparison")


def figure_teacher_view(width, height, run=FEATURED_TEACHER, colors=LEVEL_COLORS, name="teacher_view",
                        stack_alpha=0.85):
    """What one teacher chooses (top: its mix of levels, changed every 50 steps) and what it sees (bottom:
    accuracy on 32 validation problems per level). The level key is one row above the plots."""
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
    top.stackplot(steps, probs.T, colors=colors, step="post", linewidth=0, alpha=stack_alpha,
                  labels=[f"level {level}" for level in range(1, 6)])
    top.set_ylim(0, 1)
    top.set_yticks([0, 0.5, 1], ["0", "0.5", "1"])
    top.set_ylabel("share of\neach level", color=SECONDARY_INK)
    for level in range(5):
        bottom.plot(round_steps, scores[:, level], color=colors[level], linewidth=2.1)
    bottom.set_ylim(0, 100)
    bottom.set_xlim(0, 3000)
    bottom.set_ylabel("validation\naccuracy (%)", color=SECONDARY_INK)
    bottom.set_xlabel("training step", color=SECONDARY_INK)
    top.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0, 1, 0.1), mode="expand", ncol=5,
               fontsize=14, handlelength=1.0, borderaxespad=0.2)
    figure.tight_layout(pad=0.3, h_pad=0.6)
    return finish(figure, name)


def mean_curve(runs, value=lambda record: 100 * record["test_acc"]):
    """Mean and standard error over runs of a quantity logged at each evaluation (MATH-500 accuracy by
    default), using the runs that reached each step."""
    by_step = {}
    for run in runs:
        path = os.path.join(ROOT, run, "log.jsonl")
        if not os.path.exists(path):
            continue
        for record in read_log(run):
            if record["type"] == "eval":
                by_step.setdefault(record["step"], []).append(value(record))
    steps = np.array(sorted(by_step))
    mean = np.array([np.mean(by_step[step]) for step in steps])
    error = np.array([np.std(by_step[step], ddof=1) / np.sqrt(len(by_step[step])) if len(by_step[step]) > 1
                      else 0.0 for step in steps])
    return steps, mean, error


def compact_figure(width, height):
    """One plot with a fixed plot area (the same in every section-4 figure, so they line up) and room on the
    right for the legend."""
    figure = plt.figure(figsize=(width, height))
    left, bottom, plot_width, top = 0.62, 0.3, 2.78, 0.1                     # inches
    axis = figure.add_axes([left / width, bottom / height, plot_width / width, (height - bottom - top) / height])
    return figure, axis


def compact_axis(axis, ylim=(25, 46)):
    style(axis)
    axis.set_xlim(0, 3000)
    axis.set_ylim(*ylim)
    axis.set_xticks([0, 1000, 2000, 3000])
    axis.tick_params(labelsize=12.5)   # no x label: the poster says once that these are training steps


def side_legend(axis, title=None):
    legend = axis.legend(frameon=False, loc="center left", bbox_to_anchor=(1.03, 0.5), labelcolor=PRIMARY_INK,
                handlelength=1.2, handletextpad=0.45, labelspacing=0.3, fontsize=12.5, title=title, title_fontsize=12.5,
                alignment="left", borderaxespad=0)
    if title:
        legend.get_title().set_color(SECONDARY_INK)
    figure = axis.figure
    right = legend.get_window_extent(figure.canvas.get_renderer()).x1 / figure.dpi      # inches
    if right > figure.get_figwidth() - 0.02:
        print(f"WARNING: the legend ends at {right:.2f} in, past the figure width {figure.get_figwidth():.2f} in")


def figure_ablation_curves(width, height, name, curves):
    """Compact MATH-500 curves for section 4: (label, runs, color, linestyle) per curve, mean of the seeds with a
    standard-error band; the legend on the right gives the final full-MATH-test accuracy (mean of the finished
    seeds)."""
    final = final_accuracy()
    figure, axis = compact_figure(width, height)
    compact_axis(axis)
    for label, runs, color, linestyle in curves:
        steps, mean, error = mean_curve(runs)
        finished = [final[os.path.basename(run)] for run in runs if os.path.basename(run) in final]
        note = f"{np.mean(finished):.1f}%" if finished else "running"
        if 0 < len(finished) < 3:                                          # the poster says "mean of 3 seeds"
            note += f" ({len(finished)} seed{'s' if len(finished) > 1 else ''})"
        axis.fill_between(steps, mean - error, mean + error, color=color, alpha=0.13, linewidth=0)
        axis.plot(steps, mean, color=color, linewidth=2.2, linestyle=linestyle, label=f"{label}: {note}")
    axis.set_ylabel("MATH-500 (%)", color=SECONDARY_INK, fontsize=13)
    side_legend(axis, title="full MATH test at the end")
    return finish(figure, name)


def figure_levels_sft(width, height):
    """Ordinary SFT (3 seeds): MATH-500 accuracy of each level during training. All levels jump in the first
    200 steps."""
    figure, axis = compact_figure(width, height)
    compact_axis(axis, ylim=(0, 100))
    axis.set_yticks([0, 50, 100])
    for level in range(1, 6):
        steps, mean, error = mean_curve(plots.SFT_RUNS["sft"],
                                        value=lambda record, level=level: 100 * record["test_acc_by_level"][f"L{level}"])
        axis.fill_between(steps, mean - error, mean + error, color=LEVEL_COLORS[level - 1], alpha=0.15, linewidth=0)
        axis.plot(steps, mean, color=LEVEL_COLORS[level - 1], linewidth=2.2, label=f"level {level}")
    axis.axvline(200, color=BASELINE_INK, linewidth=1.1, linestyle=(0, (3, 3)))
    axis.set_ylabel("MATH-500 (%)", color=SECONDARY_INK, fontsize=13)
    side_legend(axis, title="ordinary SFT, 3 seeds")
    return finish(figure, "levels_sft")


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


# Section 4: compact curves, ordinary SFT in gray and TSCL Online (Boltzmann, every 50 steps) in orange.
TSCL = SERIES[1]
ABLATIONS = {
    "ablation_frequency": [
        ("ordinary SFT", plots.SFT_RUNS["sft"], BASELINE_INK, "-"),
        ("every 10 steps", plots.SFT_RUNS["every10"][:1], SERIES[0], "-"),      # seeds 1-2 were cancelled
        ("every 50 steps", plots.SFT_RUNS["every50"], TSCL, "-"),
        ("every 100 steps", plots.SFT_RUNS["every100"], SERIES[2], "-"),
        ("every 200 steps", plots.SFT_RUNS["every200"], SERIES[3], "-"),
    ],
    "ablation_batch": [
        ("SFT, batch 32", plots.SFT_RUNS["sft"], SERIES[0], "-"),
        ("TSCL, batch 32", plots.SFT_RUNS["every50"], SERIES[0], "--"),
        ("SFT, batch 64", plots.SFT_RUNS["sft_bs64"], SERIES[2], "-"),
        ("TSCL, batch 64", plots.SFT_RUNS["tscl_bs64"], SERIES[2], "--"),
        ("SFT, batch 128", plots.SFT_RUNS["sft_bs128"], SERIES[6], "-"),
        ("TSCL, batch 128", plots.SFT_RUNS["tscl_bs128"], SERIES[6], "--"),
    ],
    "ablation_buckets": [
        ("ordinary SFT", plots.SFT_RUNS["sft"], BASELINE_INK, "-"),
        ("TSCL, 5 levels", plots.SFT_RUNS["every50"], TSCL, "-"),
        ("TSCL, 7 subjects", plots.SFT_RUNS["subject"], SERIES[6], "-"),
    ],
    "ablation_score": [
        ("ordinary SFT", plots.SFT_RUNS["sft"], BASELINE_INK, "-"),
        ("TSCL, accuracy", plots.SFT_RUNS["every50"], TSCL, "-"),
        ("TSCL, accuracy + loss", plots.SFT_RUNS["accuracy_and_loss"], SERIES[6], "-"),
    ],
}


# Sizes in inches: 8.7 in wide for the poster's wide middle columns, 6.5 in for the outer ones.
FIGURE_SIZES = {
    "reproduction_rounds": (8.7, 2.75),
    "reproduction_distribution": (8.7, 5.0),
    "teacher_comparison": (8.7, 6.3),
    "teacher_view": (8.7, 5.9),
    "algebra": (8.7, 3.6),
    "levels_sft": (6.5, 1.75),
    "ablation_frequency": (6.5, 1.75),
    "ablation_batch": (6.5, 1.9),
    "ablation_buckets": (6.5, 1.65),
    "ablation_score": (6.5, 1.65),
}
FIGURE_FUNCTIONS = {
    "reproduction_rounds": figure_reproduction_rounds,
    "reproduction_distribution": figure_reproduction_distribution,
    "teacher_comparison": figure_teacher_comparison,
    "teacher_view": figure_teacher_view,
    "algebra": figure_algebra,
    "levels_sft": figure_levels_sft,
    **{name: (lambda width, height, name=name: figure_ablation_curves(width, height, name, ABLATIONS[name]))
       for name in ABLATIONS},
}


def all_figures(only=None):
    """{name: (svg bytes, width in inches, height in inches)} for all figures, or only the named ones."""
    return {name: (FIGURE_FUNCTIONS[name](*size), *size) for name, size in FIGURE_SIZES.items()
            if only is None or name in only}


if __name__ == "__main__":
    for name in all_figures():
        print("wrote", name)
