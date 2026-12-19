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
    figure.savefig(buffer, format="svg", dpi=300)   # dpi applies to rasterized artists only
    figure.savefig(os.path.join(FIGURE_DIR, name + ".png"), dpi=150)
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
def curve_axis(axis, ylim=(18, 46)):   # room under the curves for the legend
    style(axis)
    axis.set_xlim(0, 3000)
    axis.set_ylim(*ylim)
    axis.set_xlabel("training step", color=SECONDARY_INK)
    axis.set_ylabel("MATH-500 accuracy (%)", color=SECONDARY_INK)


def figure_sft_curves(width, height, curves, name, legend_loc="lower right", title=None, colors=None, styles=None):
    """MATH-500 accuracy during training for the given (key, label) runs, with ordinary SFT first in gray."""
    figure, axis = plt.subplots(figsize=(width, height))
    curve_axis(axis)
    for slot, (key, label) in enumerate(curves):
        color = colors[slot] if colors else (BASELINE_INK if key == "sft" else SERIES[slot - 1])
        plots.draw_curve(axis, key, label, color, EVAL_PATH, linestyle=(styles[slot] if styles else "-"))
    axis.legend(frameon=False, loc=legend_loc, labelcolor=PRIMARY_INK, handlelength=1.6)
    if title:
        axis.set_title(title, color=PRIMARY_INK, loc="left")
    figure.tight_layout(pad=0.3)
    return finish(figure, name)


def figure_teacher_distribution(width, height, run="runs/pgm/tscl_online_boltzmann_every50_s1"):
    """The teacher's mix of levels during one TSCL run (it changes every 50 steps)."""
    rows = [record for record in read_log(run) if record["type"] == "train"]
    steps = np.array([0] + [record["step"] for record in rows])
    probs = np.array([rows[0]["probs"]] + [record["probs"] for record in rows])      # (T, 5)
    figure, axis = plt.subplots(figsize=(width, height))
    style(axis)
    axis.grid(False)
    axis.stackplot(steps, probs.T, colors=LEVEL_RAMP, step="post", linewidth=0.3, edgecolor="white",
                   labels=[f"level {level}" for level in range(1, 6)])
    axis.set_xlim(0, 3000)
    axis.set_ylim(0, 1)
    axis.set_xlabel("training step", color=SECONDARY_INK)
    axis.set_ylabel("share of each level", color=SECONDARY_INK)
    handles, labels = axis.get_legend_handles_labels()
    axis.legend(handles[::-1], labels[::-1], frameon=False, loc="center left", bbox_to_anchor=(1.0, 0.5),
                fontsize=12.5, handlelength=1.0)
    figure.tight_layout(pad=0.3)
    return finish(figure, "teacher_distribution")


def figure_validation_per_level(width, height, run="runs/pgm/tscl_online_boltzmann_every50_s1"):
    """What the teacher observes: accuracy on 32 validation problems per level, every 50 steps."""
    rounds = [record for record in read_log(run) if record["type"] == "round"]
    steps = np.array([record["step"] for record in rounds])
    scores = 100 * np.array([record["scores"] for record in rounds])                   # (T, 5)
    figure, axis = plt.subplots(figsize=(width, height))
    style(axis)
    for level in range(5):
        axis.plot(steps, scores[:, level], color=LEVEL_RAMP[level], linewidth=1.8, label=f"level {level + 1}")
    axis.set_xlim(0, 3000)
    axis.set_ylim(0, 100)
    axis.set_xlabel("training step", color=SECONDARY_INK)
    axis.set_ylabel("val. accuracy (%)", color=SECONDARY_INK)
    handles, labels = axis.get_legend_handles_labels()
    axis.legend(handles[::-1], labels[::-1], frameon=False, loc="center left", bbox_to_anchor=(1.0, 0.5),
                fontsize=12.5, handlelength=1.0)
    figure.tight_layout(pad=0.3)
    return finish(figure, "validation_per_level")


def figure_algebra(width, height):
    """Algebra only (training data and test problems), 1 seed each."""
    figure, axis = plt.subplots(figsize=(width, height))
    style(axis)
    for run, label, color in [("runs/sft_qwen_dart_math_algebra_3000", "ordinary SFT", BASELINE_INK),
                              ("runs/tscl_window_qwen_dart_math_algebra_3000", "TSCL Window", SERIES[0])]:
        evals = [record for record in read_log(run) if record["type"] == "eval"]
        axis.plot([record["step"] for record in evals], [100 * record["test_acc"] for record in evals],
                  color=color, linewidth=2, label=label)
    axis.set_xlim(0, 3000)
    axis.set_ylim(35, 70)
    axis.set_xlabel("training step", color=SECONDARY_INK)
    axis.set_ylabel("Algebra accuracy (%)", color=SECONDARY_INK)
    axis.legend(frameon=False, loc="lower right", labelcolor=PRIMARY_INK, handlelength=1.6)
    figure.tight_layout(pad=0.3)
    return finish(figure, "algebra")


def figure_fixed_mixtures(width, height):
    """Fixed level mixtures, 1,000 steps, 2 seeds: how much any choice of levels changes the result."""
    final = {}
    for line in open(EVAL_PATH):
        record = json.loads(line)
        final[record["name"]] = 100 * record["accuracy"]
    rows = [("fixed_easy", "easy levels only (1-2)"), ("uniform", "uniform over levels"),
            ("sft_proportional", "ordinary SFT"), ("fixed_hard", "hard levels only (4-5)")]
    figure, axis = plt.subplots(figsize=(width, height))
    style(axis)
    axis.grid(False, axis="y")
    for row, (name, label) in enumerate(rows):
        values = [final[key] for key in sorted(final) if key.startswith(name + "_s")]
        axis.scatter(values, np.full(len(values), row), s=30, color=SERIES[0], alpha=0.45, linewidths=0, zorder=2)
        axis.scatter([np.mean(values)], [row], s=110, color=SERIES[0], edgecolors="white", linewidths=1.5, zorder=3)
        axis.text(max(values) + 0.12, row, f"{np.mean(values):.1f}", ha="left", va="center",
                  color=PRIMARY_INK, fontsize=13.5)
    axis.set_yticks(range(len(rows)), [label for _, label in rows], color=PRIMARY_INK, fontsize=14)
    axis.set_ylim(len(rows) - 0.5, -0.5)
    axis.set_xlim(38, 43)
    axis.set_xlabel("MATH test accuracy (%); small dots: seeds", color=SECONDARY_INK)
    figure.tight_layout(pad=0.3)
    return finish(figure, "fixed_mixtures")


def batch_size_finished():
    """True when every batch-size run of batch 32-128 has its final evaluation."""
    for key in ["sft_bs64", "sft_bs128", "tscl_bs64", "tscl_bs128"]:
        _, _, _, finished, planned = plots.sft_curves(key, EVAL_PATH)
        if len(finished) < planned:
            return False
    return True


def all_figures():
    """{name: (svg bytes, width in inches, height in inches)}. Widths match the poster's columns (6.03 in) and the
    inside of the cards of section 4 (5.63 in)."""
    figures = {}
    column, card = 6.03, 5.63

    def add(key, function, width, height, **kwargs):
        figures[key] = (function(width, height, **kwargs), width, height)

    add("reproduction_rounds", figure_reproduction_rounds, column, 3.6)
    add("reproduction_distribution", figure_reproduction_distribution, column, 5.2)
    add("sft_all", figure_sft_curves, column, 3.0, name="sft_all",
        curves=[("sft", "ordinary SFT"), ("every50", "TSCL Online")])
    add("teacher_distribution", figure_teacher_distribution, column, 2.55)
    add("validation_per_level", figure_validation_per_level, column, 2.55)
    add("algebra", figure_algebra, column, 2.4)
    add("fixed_mixtures", figure_fixed_mixtures, card, 2.6)
    add("ablation_frequency", figure_sft_curves, card, 3.35, name="ablation_frequency",
        curves=[("sft", "ordinary SFT"), ("every10", "every 10 steps"), ("every50", "every 50 steps"),
                ("every100", "every 100 steps"), ("every200", "every 200 steps")])
    if batch_size_finished():
        add("ablation_batch", figure_sft_curves, card, 3.35, name="ablation_batch",
            curves=[("sft", "SFT, batch 32"), ("every50", "TSCL, batch 32"), ("sft_bs64", "SFT, batch 64"),
                    ("tscl_bs64", "TSCL, batch 64"), ("sft_bs128", "SFT, batch 128"), ("tscl_bs128", "TSCL, batch 128")],
            colors=[SERIES[0], SERIES[0], SERIES[1], SERIES[1], SERIES[2], SERIES[2]],
            styles=["-", "--", "-", "--", "-", "--"])
    add("ablation_buckets", figure_sft_curves, card, 3.35, name="ablation_buckets",
        curves=[("sft", "ordinary SFT"), ("every50", "TSCL, 5 levels"), ("subject", "TSCL, 7 subjects")])
    add("ablation_score", figure_sft_curves, card, 3.35, name="ablation_score",
        curves=[("sft", "ordinary SFT"), ("every50", "TSCL, accuracy"), ("accuracy_and_loss", "TSCL, accuracy + loss")])
    return figures


if __name__ == "__main__":
    for name in all_figures():
        print("wrote", name)
