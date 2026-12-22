"""Figures (PDF) and tables (LaTeX) for the final report, sized for the ICML two-column template.

    uv run report/report_figures.py            # everything
    uv run report/report_figures.py pomdp      # only the named figures or tables

Figures go to report/figures/<name>.pdf, tables and the algorithm to report/tables/<name>.tex. One column is
3.25 in wide and the full text width 6.75 in; text in the figures is 7-8 pt in a Times-like font (STIX), so it
matches the paper's text at 100% scale. The colours are the poster's: one fixed colour per teacher (ordinary SFT
in gray), one per MATH level and one per addition task.

Runs (3 seeds unless noted), all from runs/pgm/ except the reproduction (reproduction/runs/):
  - LLM teacher comparison: lr 1e-5, 20% warmup, 3,000 steps x 32 examples, teacher every 50 steps.
  - Ablations: the same settings with one change each (see the ablation table).
  - Fixed level mixtures: 1,000 steps, 5% warmup, 2 seeds (research/sft_conclusion.md).
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402
from matplotlib import lines, patches, ticker   # noqa: E402
import numpy as np   # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "poster"))
import poster_figures as poster   # noqa: E402  (colours shared with the poster)

FIGURE_DIR = os.path.join(ROOT, "report/figures")
TABLE_DIR = os.path.join(ROOT, "report/tables")
COLUMN, FULL = 3.25, 6.75          # inches: one column, full text width (ICML)

plt.rcParams.update({
    "font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8,
    "axes.titlesize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "pdf.fonttype": 42, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.major.pad": 2, "ytick.major.pad": 2,
    "lines.linewidth": 1.2, "legend.handlelength": 1.6, "legend.frameon": False, "axes.labelpad": 2,
})

PRIMARY_INK, SECONDARY_INK, GRID, AXIS = poster.PRIMARY_INK, poster.SECONDARY_INK, poster.GRID, poster.AXIS
BASELINE_INK = poster.BASELINE_INK              # ordinary SFT (and uniform sampling in the reproduction)
SERIES = poster.SERIES
LEVEL_COLORS = poster.LEVEL_COLORS              # MATH levels 1 to 5
TASK_COLORS = poster.TASK_COLORS                # addition tasks, 1 to 9 digits
STACK_ALPHA = poster.STACK_ALPHA
TEAL = poster.TEAL                              # accent of the reproduction / mechanism figures
MANUAL_INK = "#1d3557"                          # the manual curriculum in the reproduction
TSCL = SERIES[1]                                # TSCL Online Boltzmann, the ablation teacher

# One colour per teacher, the same in the reproduction and in the LLM runs.
TEACHER_COLORS = {"Online, ε-greedy": SERIES[0], "Online, Boltzmann": SERIES[1], "Window, ε-greedy": SERIES[2],
                  "Window, Boltzmann": SERIES[3], "Sampling": SERIES[4]}
LLM_TEACHERS = [   # run prefix (seeds _s0.._s2 in runs/pgm), label
    ("sft_proportional_3000", "ordinary SFT"),
    ("tscl_online_greedy_every50", "Online, ε-greedy"),
    ("tscl_online_boltzmann_every50", "Online, Boltzmann"),
    ("tscl_window_greedy_every50", "Window, ε-greedy"),
    ("tscl_window_boltzmann_every50", "Window, Boltzmann"),
    ("tscl_sampling_every50", "Sampling"),
]
REPRODUCTION = [   # config in reproduction/runs, label, rounds read off the paper's Figure 3 (None: not solved)
    ("online_greedy_abs", "Online, ε-greedy", 5700),
    ("online_boltzmann_abs", "Online, Boltzmann", 6300),
    ("window_greedy_abs", "Window, ε-greedy", 7000),
    ("window_boltzmann_abs", "Window, Boltzmann", 7100),
    ("sampling_abs", "Sampling", 6500),
    ("combined", "Manual curriculum", 14700),
    ("uniform", "Uniform sampling", None),
]
ROUND_CAP = 20000


def color_of(label):
    return BASELINE_INK if label == "ordinary SFT" else TEACHER_COLORS[label]


# ----------------------------------------------------------------------------- data
_LOGS = {}


def read_log(run):
    """Records of a run's log.jsonl. run: a folder under runs/pgm, or a path relative to the repository."""
    path = run if "/" in run else f"runs/pgm/{run}"
    if path not in _LOGS:
        _LOGS[path] = [json.loads(line) for line in open(os.path.join(ROOT, path, "log.jsonl"))]
    return _LOGS[path]


def load_final():
    """{run name: full-MATH-test record} (accuracy, by_level, by_subject; fractions)."""
    final = {}
    for path in ["results/pgm_eval.jsonl", "results/old_runs_eval.jsonl"]:
        for line in open(os.path.join(ROOT, path)):
            record = json.loads(line)
            if record.get("num_problems", 5000) == 5000:
                final.setdefault(record["name"], record)
    return final


FINAL = load_final()


def seeds(prefix, count=3):
    return [f"{prefix}_s{seed}" for seed in range(count) if os.path.exists(os.path.join(ROOT, "runs/pgm", f"{prefix}_s{seed}"))]


def mean_and_error(values):
    """Mean and standard error over seeds (NaN error for one seed)."""
    values = np.asarray(values, dtype=float)
    error = values.std(ddof=1) / np.sqrt(len(values)) if len(values) > 1 else float("nan")
    return values.mean(), error


def final_summary(names, value=lambda record: record["accuracy"]):
    """Mean, standard error (percent) and number of seeds of a full-MATH-test quantity."""
    values = [100 * value(FINAL[name]) for name in names if name in FINAL]
    mean, error = mean_and_error(values)
    return mean, error, len(values)


def eval_curve(names, value=lambda record: record["test_acc"]):
    """Mean and standard error over runs of a quantity logged at each evaluation (every 200 steps, from step 0),
    in percent. Default: MATH-500 accuracy."""
    by_step = {}
    for name in names:
        for record in read_log(name):
            if record["type"] == "eval":
                by_step.setdefault(record["step"], []).append(100 * value(record))
    steps = np.array(sorted(by_step))
    statistics = [mean_and_error(by_step[step]) for step in steps]
    mean = np.array([statistic[0] for statistic in statistics])
    error = np.nan_to_num(np.array([statistic[1] for statistic in statistics]))
    return steps, mean, error


def moving_average(values, window):
    return poster.moving_average(np.asarray(values, dtype=float), window)


# ----------------------------------------------------------------------------- drawing helpers
def style(axis, grid=True):
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axis.spines[side].set_color(AXIS)
    axis.tick_params(colors=SECONDARY_INK, labelcolor=SECONDARY_INK)
    axis.grid(grid, color=GRID, linewidth=0.5)
    axis.set_axisbelow(True)


def label(axis, x=None, y=None):
    if x:
        axis.set_xlabel(x, color=SECONDARY_INK)
    if y:
        axis.set_ylabel(y, color=SECONDARY_INK)


def panel_title(axis, text, x=0.0):
    axis.set_title(text, loc="left", color=PRIMARY_INK, fontsize=8, pad=3, x=x)


def steps_axis(axis):
    axis.set_xlim(0, 3000)
    axis.set_xticks([0, 1000, 2000, 3000])


def save(figure, name):
    os.makedirs(FIGURE_DIR, exist_ok=True)
    path = os.path.join(FIGURE_DIR, name + ".pdf")
    figure.savefig(path)
    plt.close(figure)
    print("wrote", os.path.relpath(path, ROOT))


def node(axis, x, y, text, shape="circle", size=0.15, face="white", edge=PRIMARY_INK, fontsize=8.5):
    if shape == "circle":
        artist = patches.Circle((x, y), size, facecolor=face, edgecolor=edge, linewidth=0.8, zorder=3)
    elif shape == "square":
        artist = patches.Rectangle((x - size, y - size), 2 * size, 2 * size, facecolor=face, edgecolor=edge,
                                   linewidth=0.8, zorder=3)
    else:   # diamond
        artist = patches.Polygon([(x - size, y), (x, y + size), (x + size, y), (x, y - size)], closed=True,
                                 facecolor=face, edgecolor=edge, linewidth=0.8, zorder=3)
    axis.add_patch(artist)
    axis.text(x, y, text, ha="center", va="center", fontsize=fontsize, color=PRIMARY_INK, zorder=4)


def arrow(axis, start, end, color=PRIMARY_INK, shrink=0.0, width=0.7, style="-|>", connection="arc3"):
    axis.add_patch(patches.FancyArrowPatch(start, end, arrowstyle=style, mutation_scale=6, color=color,
                                           linewidth=width, shrinkA=shrink, shrinkB=shrink, zorder=2,
                                           connectionstyle=connection))


def box(axis, x, y, width, height, text, face="#f4f4f4", edge=AXIS, fontsize=7.5, color=PRIMARY_INK):
    axis.add_patch(patches.FancyBboxPatch((x - width / 2, y - height / 2), width, height,
                                          boxstyle="round,pad=0.0,rounding_size=0.05", facecolor=face,
                                          edgecolor=edge, linewidth=0.7, zorder=2))
    axis.text(x, y, text, ha="center", va="center", fontsize=fontsize, color=color, zorder=3, linespacing=1.25)


# ----------------------------------------------------------------------------- background figures
def figure_pomdp():
    """TSCL's POMDP: the teacher's actions (task mixes) change the hidden student, which emits scores; the rewards
    are the score changes."""
    width, height = COLUMN, 1.45
    figure = plt.figure(figsize=(width, height))
    axis = figure.add_axes([0, 0, 1, 1])
    axis.set_xlim(0, width)
    axis.set_ylim(0, height)
    axis.axis("off")
    columns = [0.36, 1.06, 1.76]
    row_action, row_state, row_score = 1.23, 0.74, 0.25
    names = ["t", "t+1", "t+2"]
    for column, name in zip(columns, names):
        node(axis, column, row_action, f"$a_{{{name}}}$", shape="square", size=0.13)
        node(axis, column, row_state, f"$s_{{{name}}}$", size=0.15)
        node(axis, column, row_score, f"$o_{{{name}}}$", size=0.15, face="#dbe9fb")
    for left, right, name in zip(columns[:-1], columns[1:], names[1:]):
        arrow(axis, (left + 0.15, row_state), (right - 0.15, row_state))                       # s_t -> s_t+1
        arrow(axis, (left + 0.11, row_action - 0.08), (right - 0.12, row_state + 0.09))        # a_t -> s_t+1
        middle = (left + right) / 2
        node(axis, middle, row_score, f"$r_{{{name}}}$", shape="diamond", size=0.15, face="#fde3d3", fontsize=7.5)
        arrow(axis, (left + 0.15, row_score), (middle - 0.15, row_score))                     # o_t -> r_t+1
        arrow(axis, (right - 0.15, row_score), (middle + 0.15, row_score))                    # o_t+1 -> r_t+1
    for column in columns:
        arrow(axis, (column, row_state - 0.15), (column, row_score + 0.15))                   # s_t -> o_t
    axis.text(columns[-1] + 0.12, row_state, "  ...", fontsize=8, color=SECONDARY_INK, va="center")
    for y, text in [(row_action, "action"), (row_state, "hidden state"), (row_score, "observation")]:
        axis.text(2.2, y, text, fontsize=7, color=SECONDARY_INK, va="center")
    save(figure, "pomdp")


def figure_batch_round():
    """One round of batch TSCL: the teacher's task mix a_t sets the training distribution, the student trains M
    steps on it, every task is scored on its validation set, and the score changes are the rewards."""
    width, height = COLUMN, 1.75
    figure = plt.figure(figsize=(width, height))
    axis = figure.add_axes([0, 0, 1, 1])
    axis.set_xlim(0, width)
    axis.set_ylim(0, height)
    axis.axis("off")
    top, bottom, left, right = 1.3, 0.25, 0.62, 2.5
    box(axis, left, top, 1.08, 0.42, "teacher\n$Q(k)$ per task, policy $\\pi$", face="#fdeee5")
    box(axis, right, top, 1.36, 0.42, "student: $M$ training steps on\n$p_t(x) = \\Sigma_k\\, a_t(k)\\, p_k(x)$",
        face="#eaf2fd")
    box(axis, right, bottom, 1.36, 0.42, "validation scores\n$o_t(k)$ for every task $k$", face="#eaf2fd")
    box(axis, left, bottom, 1.08, 0.42, "reward\n$r_t(k) = o_t(k) - o_{t-1}(k)$", face="#fdeee5")
    arrow(axis, (left + 0.56, top), (right - 0.7, top))
    arrow(axis, (right, top - 0.22), (right, bottom + 0.22))
    arrow(axis, (right - 0.7, bottom), (left + 0.56, bottom))
    arrow(axis, (left, bottom + 0.22), (left, top - 0.22))
    axis.text(left - 0.06, (top + bottom) / 2, "update $Q$", fontsize=7, color=SECONDARY_INK, va="center", ha="right")
    axis.text((left + right) / 2 + 0.02, bottom + 0.06, "$o_t$", fontsize=7.5, color=SECONDARY_INK, ha="center")
    # the action: a real task mix of the Window (Boltzmann) teacher on MATH (5 levels)
    rounds = [record for record in read_log("tscl_window_boltzmann_every50_s0") if record["type"] == "train"]
    probs = np.array(next(record["probs"] for record in rounds if record["step"] > 500))
    inset = figure.add_axes([(left + right) / 2 / width - 0.065, (top + 0.04) / height, 0.13, 0.15])
    inset.bar(range(5), probs, color=LEVEL_COLORS, width=0.75)
    inset.set_ylim(0, max(probs) * 1.05)
    inset.axis("off")
    axis.text((left + right) / 2 + 0.02, top - 0.1, "task mix $a_t$", fontsize=7, color=SECONDARY_INK, ha="center",
              va="top")
    save(figure, "batch_round")


def figure_teacher_mechanisms(run="reproduction/runs/online_greedy_abs_s0", task=2, window=10, alpha=0.1,
                              now=845, start=700, end=1000):
    """How each teacher turns one task's scores into an estimate of learning progress, on a real score history
    (3-digit addition, reproduction run Online epsilon-greedy, seed 0). Top: the last rounds before round `now` and what each teacher uses.
    Bottom: each teacher's estimate over the whole rise (computed from the same scores)."""
    rounds = [record for record in read_log(run) if record["type"] == "round"]
    scores = 100 * np.array([record["scores"][task] for record in rounds])        # (T,) one score per round
    changes = np.diff(scores, prepend=scores[0])                                   # (T,) r_t = o_t - o_{t-1}

    def slope(first, last):
        x = np.arange(first, last + 1)
        return np.polyfit(x, scores[first:last + 1], 1)[0]

    span = np.arange(start, end + 1)
    warm = start - 100                                     # start the running estimates earlier, so Q has settled
    estimates = {}
    q_value, online = 0.0, {}
    for t in range(warm, end + 1):                          # Online: EMA of the score changes
        q_value = alpha * changes[t] + (1 - alpha) * q_value
        online[t] = q_value
    estimates["Online"] = np.array([online[t] for t in span])
    q_value, windowed = 0.0, {}
    for t in range(warm, end + 1):                          # Window: EMA of the slope over the last K scores
        q_value = alpha * slope(t - window + 1, t) + (1 - alpha) * q_value
        windowed[t] = q_value
    estimates["Window"] = np.array([windowed[t] for t in span])
    random_generator = np.random.default_rng(0)             # Sampling: one of the last K changes, at random
    estimates["Sampling"] = np.array([changes[random_generator.integers(t - window + 1, t + 1)] for t in span])
    reference = np.array([slope(t - 20, t + 20) for t in span])   # the learning curve's slope (41-round fit)

    figure, axes = plt.subplots(2, 3, figsize=(FULL, 2.45), sharey="row",
                                gridspec_kw={"height_ratios": [1.1, 1]})
    zoom = np.arange(now - 44, now + 1)
    for column, name in enumerate(["Online", "Window", "Sampling"]):
        axis = axes[0, column]
        style(axis)
        axis.scatter(zoom, scores[zoom], s=3.5, color=SECONDARY_INK, zorder=3, linewidths=0)
        if name == "Online":                                # each change, faded by its weight in the EMA
            for back, t in enumerate(range(now, now - 25, -1)):
                axis.plot([t, t], [scores[t - 1], scores[t]], color=TEAL, linewidth=2.2,
                          alpha=max((1 - alpha) ** back, 0.12), zorder=4, solid_capstyle="butt")
        elif name == "Window":
            recent = np.arange(now - window + 1, now + 1)
            axis.scatter(recent, scores[recent], s=6, color=TEAL, zorder=4, linewidths=0)
            fit = np.polyfit(recent, scores[recent], 1)
            x = np.array([recent[0] - 2, recent[-1] + 1])
            axis.plot(x, np.polyval(fit, x), color=TEAL, linewidth=1.3, zorder=4)
        else:
            drawn = random_generator.integers(now - window + 1, now + 1)
            for t in range(now - window + 1, now + 1):
                axis.plot([t, t], [scores[t - 1], scores[t]], color=TEAL, linewidth=2.8 if t == drawn else 2.0,
                          alpha=1.0 if t == drawn else 0.3, zorder=4, solid_capstyle="butt")
        panel_title(axis, name)
        axis.set_xlim(zoom[0] - 1, zoom[-1] + 1)
        axis.xaxis.set_major_locator(ticker.MultipleLocator(20))

        bottom = axes[1, column]
        style(bottom)
        bottom.plot(span, reference, color=SECONDARY_INK, linewidth=0.9, linestyle=(0, (3, 2)), zorder=3)
        bottom.plot(span, estimates[name], color=TEAL, linewidth=0.9 if name == "Sampling" else 1.1, zorder=4)
        bottom.axhline(0, color=AXIS, linewidth=0.6, zorder=2)
        bottom.set_xlim(start, end)
        bottom.xaxis.set_major_locator(ticker.MultipleLocator(100))
        bottom.axvline(now, color=AXIS, linewidth=0.6, linestyle=(0, (1, 1.5)), zorder=1)
        label(bottom, x="teacher round")
    label(axes[0, 0], y=f"score of the {task + 1}-digit\ntask (%)")
    label(axes[1, 0], y="estimate of learning\nprogress (points/round)")
    axes[1, 0].set_ylim(-4, 8)
    axes[1, 0].legend(handles=[lines.Line2D([], [], color=TEAL, linewidth=1.1, label="teacher's estimate"),
                               lines.Line2D([], [], color=SECONDARY_INK, linewidth=0.9, linestyle=(0, (3, 2)),
                                            label="slope of the learning curve")],
                      loc="upper left", fontsize=6.5, handlelength=1.8, borderaxespad=0.1)
    figure.tight_layout(pad=0.3, h_pad=0.6, w_pad=0.5)
    save(figure, "teacher_mechanisms")


# ----------------------------------------------------------------------------- reproduction (LSTM addition)
def reproduction_runs(config):
    """Finished runs of a reproduction config: (folder, list of round records, solved round or None)."""
    runs = []
    for seed in range(3):
        folder = f"reproduction/runs/{config}_s{seed}"
        if not os.path.exists(os.path.join(ROOT, folder, "log.jsonl")):
            continue
        records = read_log(folder)
        end = [record for record in records if record["type"] == "end"]
        if end:
            runs.append((folder, [record for record in records if record["type"] == "round"], end[-1]["solved_round"]))
    return runs


def figure_reproduction_task_mix(run="reproduction/runs/sampling_s0", window=150, max_round=7500):
    """The curriculum that emerges: the Sampling teacher's task mix (top, moving average over 150 rounds) and each
    task's validation accuracy (bottom), first 7,500 rounds of seed 0."""
    rounds = [record for record in read_log(run) if record["type"] == "round" and record["round"] <= max_round]
    steps = np.array([record["round"] for record in rounds])
    probs = moving_average(np.array([record["probs"] for record in rounds]), window)       # (T, 9)
    scores = 100 * np.array([record["scores"] for record in rounds])                        # (T, 9)
    figure, (top, bottom) = plt.subplots(2, 1, figsize=(COLUMN, 2.35), sharex=True,
                                         gridspec_kw={"height_ratios": [1.1, 1]})
    for axis in (top, bottom):
        style(axis)
    top.grid(False)
    top.stackplot(steps, probs.T, colors=TASK_COLORS, linewidth=0, alpha=STACK_ALPHA, rasterized=True)
    top.set_ylim(0, 1)
    top.set_yticks([0, 0.5, 1], ["0", "0.5", "1"])
    label(top, y="share of\neach task")
    for task in range(9):
        bottom.plot(steps, scores[:, task], color=TASK_COLORS[task], linewidth=0.8, rasterized=True)
    bottom.set_ylim(0, 102)
    bottom.set_yticks([0, 50, 100])
    bottom.set_xlim(0, steps[-1])
    bottom.xaxis.set_major_formatter(ticker.FuncFormatter(lambda value, _: f"{value / 1000:.0f}k"))
    label(bottom, x="teacher round", y="validation\naccuracy (%)")
    for task in range(9):   # colour key on the right: 1 digit at the bottom, like the stack
        top.add_patch(patches.Rectangle((1.015, 0.03 + task * 0.105), 0.035, 0.09, color=TASK_COLORS[task],
                                        alpha=STACK_ALPHA, transform=top.transAxes, clip_on=False))
        top.text(1.06, 0.075 + task * 0.105, f"{task + 1}", transform=top.transAxes, fontsize=6.5, va="center",
                 color=PRIMARY_INK)
    top.text(1.015, 1.0, "digits", transform=top.transAxes, fontsize=6.5, va="bottom", color=SECONDARY_INK)
    figure.tight_layout(pad=0.3, h_pad=0.4)
    figure.subplots_adjust(right=0.9)
    save(figure, "reproduction_task_mix")


# ----------------------------------------------------------------------------- LLM SFT on MATH
def loss_curve(names, kind, smooth=21):
    """Mean and standard error over runs of the training loss (kind "train": the batch's mean token loss, logged
    every 10 steps from step 10, centred moving average over `smooth` logged points per run, shorter at the ends)
    or the validation loss (kind "val": mean token loss on one reference solution of each validation problem,
    logged every 50 steps from step 0). Returns steps (S,), mean (S,), standard error (S,)."""
    curves = []
    for name in names:
        by_step = {record["step"]: record["loss"] for record in read_log(name) if record["type"] == kind}
        steps = sorted(by_step)
        values = np.array([by_step[step] for step in steps])                       # (S,)
        if kind == "train" and smooth > 1:
            half = smooth // 2
            values = np.array([values[max(0, index - half):index + half + 1].mean() for index in range(len(values))])
        curves.append(dict(zip(steps, values)))
    common = sorted(set.intersection(*[set(curve) for curve in curves]))
    stacked = np.array([[curve[step] for step in common] for curve in curves])     # (runs, S)
    error = stacked.std(axis=0, ddof=1) / np.sqrt(len(curves)) if len(curves) > 1 else np.zeros(len(common))
    return np.array(common), stacked.mean(axis=0), error


def figure_llm_teachers():
    """Every teacher and ordinary SFT (3 seeds each): training loss, validation loss (the validation problems the
    teachers score) and MATH-500 accuracy, from step 0."""
    figure, axes = plt.subplots(1, 3, figsize=(FULL, 2.05))
    for prefix, name in LLM_TEACHERS:
        names = seeds(prefix)
        color = color_of(name)
        for axis, (steps, mean, error) in zip(axes, [loss_curve(names, "train"), loss_curve(names, "val"),
                                                     eval_curve(names)]):
            axis.fill_between(steps, mean - error, mean + error, color=color, alpha=0.12, linewidth=0)
            axis.plot(steps, mean, color=color, linewidth=1.5 if name == "ordinary SFT" else 1.0,
                      zorder=3 if name == "ordinary SFT" else 2, label=name)
    for axis, title, y in zip(axes, ["(a) training loss", "(b) validation loss", "(c) test accuracy (MATH-500)"],
                              ["mean token loss", "mean token loss", "accuracy (%)"]):
        style(axis)
        steps_axis(axis)
        panel_title(axis, title)
        label(axis, x="training step", y=y)
    axes[2].set_ylim(25, 47)
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", ncol=6, bbox_to_anchor=(0.5, 1.0), fontsize=7,
                  handlelength=1.8, columnspacing=1.4)
    figure.tight_layout(pad=0.3, w_pad=1.0, rect=(0, 0, 1, 0.91))
    save(figure, "llm_teachers")


def figure_llm_teacher_view(run="tscl_window_boltzmann_every50_s0"):
    """What the Window (Boltzmann) teacher chooses (its mix of levels, changed every 50 steps) and what it sees
    (accuracy on 32 validation problems per level), seed 0."""
    records = read_log(run)
    train = [record for record in records if record["type"] == "train" and "probs" in record]
    steps = np.array([0] + [record["step"] for record in train])
    probs = np.array([train[0]["probs"]] + [record["probs"] for record in train])        # (T, 5)
    rounds = [record for record in records if record["type"] == "round"]
    round_steps = np.array([record["step"] for record in rounds])
    scores = 100 * np.array([record["scores"] for record in rounds])                    # (R, 5)
    figure, (top, bottom) = plt.subplots(2, 1, figsize=(COLUMN, 2.35), sharex=True)
    for axis in (top, bottom):
        style(axis)
    top.grid(False)
    top.stackplot(steps, probs.T, colors=LEVEL_COLORS, step="post", linewidth=0, alpha=STACK_ALPHA,
                  labels=[f"level {level}" for level in range(1, 6)])
    top.set_ylim(0, 1)
    top.set_yticks([0, 0.5, 1], ["0", "0.5", "1"])
    label(top, y="share of\neach level")
    for level in range(5):
        bottom.plot(round_steps, scores[:, level], color=LEVEL_COLORS[level], linewidth=1.0)
    bottom.set_ylim(0, 100)
    steps_axis(bottom)
    label(bottom, x="training step", y="validation\naccuracy (%)")
    top.legend(loc="lower left", bbox_to_anchor=(0, 1.0, 1, 0.1), mode="expand", ncol=5, fontsize=7,
               handlelength=1.0, borderaxespad=0.2)
    figure.tight_layout(pad=0.3, h_pad=0.4)
    save(figure, "llm_teacher_view")


def figure_llm_algebra():
    """Training and testing on Algebra only: Algebra problems of MATH-500 (124), mean of 3 seeds."""
    figure, axis = plt.subplots(figsize=(COLUMN, 1.6))
    style(axis)
    for prefix, name, color in [("sft_proportional_3000_algebra", "ordinary SFT", BASELINE_INK),
                                ("tscl_online_boltzmann_every50_algebra", "TSCL Online, Boltzmann", TSCL)]:
        steps, mean, error = eval_curve(seeds(prefix))
        axis.fill_between(steps, mean - error, mean + error, color=color, alpha=0.15, linewidth=0)
        axis.plot(steps, mean, color=color, linewidth=1.3, label=name)
    steps_axis(axis)
    axis.set_ylim(40, 70)
    label(axis, x="training step", y="accuracy on Algebra\nin MATH-500 (%)")
    axis.legend(loc="lower right", fontsize=7)
    figure.tight_layout(pad=0.3)
    save(figure, "llm_algebra")


# ----------------------------------------------------------------------------- ablations (section 4)
SFT_DEFAULT = "sft_proportional_3000"
TSCL_DEFAULT = "tscl_online_boltzmann_every50"


def gain_by_step(names, step=200):
    """Share of the MATH-500 gain (step 3,000 vs step 0) reached at `step`, from the mean curve."""
    steps, mean, _ = eval_curve(names)
    return (mean[steps == step][0] - mean[0]) / (mean[-1] - mean[0])


def level_accuracies(prefix, count=2):
    """(seeds, 5) full-MATH-test accuracy per level, in percent."""
    return np.array([[100 * FINAL[f"{prefix}_s{seed}"]["by_level"][f"L{level}"] for level in range(1, 6)]
                     for seed in range(count)])


def section_four_figure():
    """A section-4 figure: one plot across the column; finish_section_four puts the legend on top and sets the
    height."""
    figure = plt.figure(figsize=(COLUMN, 3.0))
    axis = figure.add_axes([0.1, 0.1, 0.8, 0.5])
    style(axis)
    steps_axis(axis)
    return figure, axis


def finish_section_four(figure, axis, name, columns=2, title=None, order=None, plot_height=1.65):
    """Legend above the plot, spread over its full width (`columns` columns, filled column by column; `order`
    reorders the entries), then the figure height is set so the plot area is plot_height inches tall whatever
    the number of legend rows."""
    left, right, bottom, top, gap = 0.40, 0.10, 0.30, 0.03, 0.06                # inches
    width = COLUMN
    handles, labels = axis.get_legend_handles_labels()
    if order is not None:
        handles, labels = [handles[index] for index in order], [labels[index] for index in order]

    def place(height):
        figure.set_size_inches(width, height)
        axis.set_position([left / width, bottom / height, (width - left - right) / width, plot_height / height])

    place(plot_height + 2.0)
    legend = axis.legend(handles, labels, loc="lower left", bbox_to_anchor=(0, 1 + gap / plot_height, 1, 0),
                         mode="expand", ncol=columns, fontsize=6.5, handlelength=1.6, handletextpad=0.4,
                         labelspacing=0.3, columnspacing=1.0, borderaxespad=0, title=title, title_fontsize=6.5,
                         alignment="left")
    if title:
        legend.get_title().set_color(SECONDARY_INK)
    extent = legend.get_window_extent(figure.canvas.get_renderer())
    place(bottom + plot_height + gap + extent.height / figure.dpi + top)
    extent = legend.get_window_extent(figure.canvas.get_renderer())
    if extent.x1 / figure.dpi > width - 0.01 or extent.y1 / figure.dpi > figure.get_figheight():
        print(f"  WARNING: the legend of {name} does not fit in the figure")
    save(figure, name)


def figure_ablation_start():
    """4.1: ordinary SFT, MATH-500 accuracy per level (3 seeds). The base model already solves part of every level,
    and every level gains in the first 200 steps (dashed line)."""
    figure, axis = section_four_figure()
    names = seeds(SFT_DEFAULT)
    for level in range(1, 6):
        steps, mean, error = eval_curve(names, value=lambda record, level=level: record["test_acc_by_level"][f"L{level}"])
        axis.fill_between(steps, mean - error, mean + error, color=LEVEL_COLORS[level - 1], alpha=0.15, linewidth=0)
        axis.plot(steps, mean, color=LEVEL_COLORS[level - 1], linewidth=1.2, label=f"level {level}")
    axis.axvline(200, color=BASELINE_INK, linewidth=0.8, linestyle=(0, (3, 2)))
    axis.set_ylim(0, 100)
    label(axis, x="training step", y="MATH-500 accuracy (%)")
    finish_section_four(figure, axis, "ablation_start", columns=5)
    print(f"  share of the MATH-500 gain reached at step 200: {100 * gain_by_step(names):.0f}%")


BATCH_COLORS = {32: SERIES[0], 64: SERIES[2], 128: SERIES[6], 256: SERIES[3]}
VALIDATION_COLORS = {32: SERIES[0], 128: SERIES[6], 256: SERIES[3]}
ABLATIONS = {   # figure: curves (legend label, run prefix, colour, line style); ordinary SFT solid, TSCL dashed
    "ablation_frequency": [   # 4.2: how often the teacher acts (3,000 / steps = rounds)
        ("ordinary SFT", SFT_DEFAULT, BASELINE_INK, "-"),
        ("every 10 steps", "tscl_online_boltzmann_every10", SERIES[0], "-"),
        ("every 50 steps", TSCL_DEFAULT, TSCL, "-"),
        ("every 100 steps", "tscl_online_boltzmann_every100", SERIES[2], "-"),
        ("every 200 steps", "tscl_online_boltzmann_every200", SERIES[3], "-"),
    ],
    "ablation_batch": [   # 4.2: more examples per round
        curve for size, color in BATCH_COLORS.items() for curve in [
            (f"SFT, batch {size}", SFT_DEFAULT if size == 32 else f"sft_proportional_3000_bs{size}", color, "-"),
            (f"TSCL, batch {size}", TSCL_DEFAULT if size == 32 else f"tscl_online_boltzmann_every50_bs{size}", color,
             (0, (3, 1.5)))]
    ],
    "ablation_tasks": [   # 4.3: levels or subjects as the tasks
        ("ordinary SFT", SFT_DEFAULT, BASELINE_INK, "-"),
        ("TSCL, 5 levels", TSCL_DEFAULT, TSCL, "-"),
        ("TSCL, 7 subjects", "tscl_online_boltzmann_every50_subject", SERIES[6], "-"),
    ],
    "ablation_score": [   # 4.4: the teacher's score
        ("ordinary SFT", SFT_DEFAULT, BASELINE_INK, "-"),
        ("TSCL, accuracy", TSCL_DEFAULT, TSCL, "-"),
        ("TSCL, accuracy + loss", "tscl_online_boltzmann_every50_accuracy_and_loss", SERIES[6], "-"),
    ],
    "ablation_validation_size": [   # 4.4: validation problems per level (TSCL every 100 steps)
        curve for size, color in VALIDATION_COLORS.items() for curve in [
            (f"SFT, {size} per level", SFT_DEFAULT if size == 32 else f"sft_proportional_3000_val{size}", color, "-"),
            (f"TSCL, {size} per level", "tscl_online_boltzmann_every100" + ("" if size == 32 else f"_val{size}"), color,
             (0, (3, 1.5)))]
    ],
}


def figure_ablation(name):
    """MATH-500 accuracy during training (mean of the seeds, standard-error band); the legend gives the final
    full-MATH-test accuracy (mean of the seeds). With ordinary SFT and TSCL at several settings, the legend has
    the SFT curves in its first column and the TSCL curves in its second."""
    figure, axis = section_four_figure()
    curves = ABLATIONS[name]
    for label_text, prefix, color, line_style in curves:
        names = seeds(prefix)
        steps, mean, error = eval_curve(names)
        final, _, count = final_summary(names)
        note = f"{final:.1f}%" + (f" ({count} seed{'s' if count > 1 else ''})" if count < 3 else "")
        axis.fill_between(steps, mean - error, mean + error, color=color, alpha=0.13, linewidth=0)
        axis.plot(steps, mean, color=color, linewidth=1.1, linestyle=line_style, label=f"{label_text}: {note}")
    axis.set_ylim(35, 46)                     # cut: step 0 (the base model, about 27%) is below the axis
    axis.set_yticks([35, 40, 45])
    label(axis, x="training step", y="MATH-500 accuracy (%)")
    paired = all(curve[0].startswith(("SFT,", "TSCL,")) for curve in curves)
    order = ([index for index, curve in enumerate(curves) if curve[0].startswith("SFT,")]
             + [index for index, curve in enumerate(curves) if curve[0].startswith("TSCL,")]) if paired else None
    finish_section_four(figure, axis, name, title="full MATH test at the end", order=order)


# ----------------------------------------------------------------------------- tables (booktabs, ICML style)
def number(summary):
    mean, error, count = summary
    if count == 0:
        return "--"
    if count == 1:
        return f"${mean:.1f}$\\textsuperscript{{1}}"
    return f"${mean:.1f} \\pm {error:.1f}$"


def write_table(name, text):
    os.makedirs(TABLE_DIR, exist_ok=True)
    path = os.path.join(TABLE_DIR, name + ".tex")
    open(path, "w").write(text.strip() + "\n")
    print("wrote", os.path.relpath(path, ROOT))


def thousands(value):
    return f"{value:,}".replace(",", "{,}")


def table_reproduction():
    rows = []
    for config, name, paper in REPRODUCTION:
        runs = reproduction_runs(config)
        solved = [solved_round for _, _, solved_round in runs if solved_round is not None]
        name_tex = name.replace("ε", "$\\epsilon$")
        paper_tex = thousands(paper) if paper else "not solved"
        if solved and len(solved) == len(runs):
            each = ", ".join(thousands(value) for value in sorted(solved))
            rows.append(f"{name_tex} & {thousands(round(np.mean(solved)))} & {each} & {paper_tex} \\\\")
        else:
            rows.append(f"{name_tex} & -- & not solved & {paper_tex} \\\\")
        if config == "sampling_abs":
            rows.append("\\midrule")
    write_table("table_reproduction", r"""
\begin{table}[t]
\caption{Reproduction of TSCL on LSTM addition (1 to 9 digits): teacher rounds until the validation accuracy
reaches 99\%. Runs that did not reach it were stopped after 20{,}000 rounds (manual curriculum and uniform sampling:
1 seed each). Paper: read off its Figure~3.}
\label{tab:reproduction}
\centering
\small
\setlength{\tabcolsep}{4pt}
\begin{tabular}{@{}lrrr@{}}
\toprule
 & \multicolumn{2}{c}{Ours} & Paper \\
\cmidrule(lr){2-3}
Teacher & mean & each seed & \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}""")


def table_llm_setup():
    write_table("table_llm_setup", r"""
\begin{table}[t]
\caption{Setup of TSCL for supervised fine-tuning (SFT) of an LLM on MATH.}
\label{tab:llm-setup}
\centering
\small
\begin{tabular}{@{}lp{0.72\columnwidth}@{}}
\toprule
Student & Qwen3-0.6B-Base, plain prompt (no chat template) \\
Training data & DART-Math pool: about 1.6M correct solutions to the 7{,}500 MATH training problems, sampled from
DeepSeekMath-7B-RL (about 200 per problem) \\
Tasks & the 5 MATH difficulty levels \\
Validation & 32 training problems per level held out with all their solutions; the same split in every run \\
Round & 50 training steps; then $o_t(k)$ = accuracy (greedy decoding) on the 32 validation problems of level $k$ \\
Training & 3{,}000 steps $\times$ 32 examples, AdamW, learning rate $10^{-5}$, 20\% warmup, cosine decay \\
Teachers & $\epsilon = 0.1$, $\tau = 0.01$, $\alpha = 0.1$, $K = 10$ \\
Baseline & ordinary SFT: the same data sampled at random \\
Test & MATH-500 every 200 steps; full MATH test (5{,}000 problems) at the end; 3 seeds per configuration \\
\bottomrule
\end{tabular}
\end{table}""")


def table_paper_vs_ours():
    base = 100 * FINAL["Qwen3-0.6B-Base"]["accuracy"]
    write_table("table_paper_vs_ours", r"""
\begin{table}[t]
\caption{The conditions TSCL relies on, in the paper's setting and in ours.}
\label{tab:paper-vs-ours}
\centering
\small
\setlength{\tabcolsep}{4pt}
\begin{tabular}{@{}lp{0.25\columnwidth}p{0.25\columnwidth}@{}}
\toprule
 & Paper: LSTM, addition & Ours: LLM, MATH \\
\midrule
Student at the start & random weights, 0\% on every task & pretrained, """ + f"{base:.1f}" + r"""\% on the MATH test \\
Tasks & 9 number lengths & 5 difficulty levels \\
Tasks are learned & one after another & together, mostly in the first 200 steps \\
Examples per round & 40{,}960 & 1{,}600 \\
Rounds & 5{,}700 to 7{,}100 until solved & 60 \\
Validation per task & about 455 & 32 \\
Std.\ error of a score at 50\% & 2.3 points & 8.8 points \\
\bottomrule
\end{tabular}
\end{table}""")


def table_llm_results():
    rows = []
    base = FINAL["Qwen3-0.6B-Base"]
    base_math500 = eval_curve(seeds(SFT_DEFAULT))[1][0]
    rows.append(f"base model & ${100 * base['accuracy']:.1f}$ & ${base_math500:.1f}$ \\\\")
    rows.append("\\midrule")
    for prefix, name in LLM_TEACHERS:
        names = seeds(prefix)
        steps, mean, error = eval_curve(names)
        name_tex = name.replace("ε", "$\\epsilon$")
        rows.append(f"{name_tex} & {number(final_summary(names))} & ${mean[-1]:.1f} \\pm {error[-1]:.1f}$ \\\\")
        if name == "ordinary SFT":
            rows.append("\\midrule")
    algebra_rows = []
    algebra_base = eval_curve(seeds("sft_proportional_3000_algebra"))[1][0]
    algebra_rows.append(f"base model & ${100 * base['by_subject']['Algebra']:.1f}$ & ${algebra_base:.1f}$ \\\\")
    for prefix, name in [("sft_proportional_3000_algebra", "ordinary SFT"),
                         ("tscl_online_boltzmann_every50_algebra", "Online, Boltzmann")]:
        names = seeds(prefix)
        steps, mean, error = eval_curve(names)
        algebra = final_summary(names, value=lambda record: record["by_subject"]["Algebra"])
        algebra_rows.append(f"{name} & {number(algebra)} & ${mean[-1]:.1f} \\pm {error[-1]:.1f}$ \\\\")
    write_table("table_llm_results", r"""
\begin{table}[t]
\caption{Accuracy (\%) after 3{,}000 steps of SFT, mean of 3 seeds $\pm$ standard error. Top: all of MATH (full
test: 5{,}000 problems; MATH-500: 500). Bottom: training and testing on Algebra only (Algebra problems of the full
test: 1{,}187; of MATH-500: 124).}
\label{tab:llm-results}
\centering
\small
\begin{tabular}{lcc}
\toprule
Teacher & Full MATH test & MATH-500 \\
\midrule
""" + "\n".join(rows) + r"""
\midrule
\multicolumn{3}{@{}l}{\textit{Algebra only}} \\
""" + "\n".join(algebra_rows) + r"""
\bottomrule
\end{tabular}
\end{table}""")


def table_ablations():
    def row(setting, sft_prefix, tscl_prefix):
        sft = number(final_summary(seeds(sft_prefix))) if sft_prefix else "--"
        return f"\\quad {setting} & {sft} & {number(final_summary(seeds(tscl_prefix)))} \\\\"
    groups = [
        ("Teacher acts every (steps)", [
            row("10 (300 rounds)", None, "tscl_online_boltzmann_every10"),
            row("100 (30 rounds)", None, "tscl_online_boltzmann_every100"),
            row("200 (15 rounds)", None, "tscl_online_boltzmann_every200")]),
        ("Batch size (examples per step)", [
            row(f"{size}", f"sft_proportional_3000_bs{size}", f"tscl_online_boltzmann_every50_bs{size}")
            for size in (64, 128, 256)]),
        ("Tasks", [row("7 subjects", None, "tscl_online_boltzmann_every50_subject")]),
        ("Teacher's score", [row("accuracy and loss", None, "tscl_online_boltzmann_every50_accuracy_and_loss")]),
        ("Validation problems per level, every 100 steps", [
            row("32", SFT_DEFAULT, "tscl_online_boltzmann_every100"),
            row("128", "sft_proportional_3000_val128", "tscl_online_boltzmann_every100_val128"),
            row("256", "sft_proportional_3000_val256", "tscl_online_boltzmann_every100_val256")]),
    ]
    body = [f"Default & {number(final_summary(seeds(SFT_DEFAULT)))} & {number(final_summary(seeds(TSCL_DEFAULT)))} \\\\"]
    for title, rows in groups:
        body.append("\\midrule")
        body.append(f"\\multicolumn{{3}}{{@{{}}l}}{{\\textit{{{title}}}}} \\\\")
        body.extend(rows)
    write_table("table_ablations", r"""
\begin{table}[t]
\caption{Ablations: full MATH test accuracy (\%) after 3{,}000 steps, mean of 3 seeds $\pm$ standard error
(\textsuperscript{1}: 1 seed). TSCL is Online with a Boltzmann policy. Default: teacher every 50 steps (60 rounds),
batch size 32, the 5 levels as tasks, validation accuracy as the score, 32 validation problems per level. Each block
changes one setting. --: ordinary SFT does not depend on the setting (default: first row).}
\label{tab:ablations}
\centering
\small
\begin{tabular}{lcc}
\toprule
Setting & Ordinary SFT & TSCL \\
\midrule
""" + "\n".join(body) + r"""
\bottomrule
\end{tabular}
\end{table}""")


def table_fixed_mixtures():
    rows = []
    base = FINAL["Qwen3-0.6B-Base"]
    rows.append("base model & " + " & ".join(f"{100 * base['by_level'][f'L{level}']:.1f}" for level in range(1, 6))
                + f" & {100 * base['accuracy']:.1f} \\\\")
    rows.append("\\midrule")
    for prefix, name in [("fixed_easy", "easy only (1--2)"), ("uniform", "uniform"),
                         ("sft_proportional", "ordinary SFT"), ("fixed_hard", "hard only (4--5)")]:
        per_level = level_accuracies(prefix).mean(axis=0)
        overall = final_summary([f"{prefix}_s{seed}" for seed in range(2)])
        rows.append(f"{name} & " + " & ".join(f"{value:.1f}" for value in per_level) + f" & {number(overall)} \\\\")
    write_table("table_fixed_mixtures", r"""
\begin{table}[t]
\caption{Fixed mixes of levels (1{,}000 steps, 2 seeds): full MATH test accuracy (\%) per level and overall.
Ordinary SFT samples levels in proportion to their size.}
\label{tab:fixed-mixtures}
\centering
\small
\setlength{\tabcolsep}{4pt}
\begin{tabular}{lrrrrrc}
\toprule
Training levels & L1 & L2 & L3 & L4 & L5 & All \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}""")


def algorithm_tscl_sft():
    write_table("algorithm_tscl_sft", r"""
\begin{algorithm}[t]
\caption{Batch TSCL for SFT of an LLM. Window uses the slope of the last $K$ scores as $r_t(k)$. Sampling keeps
the last $K$ rewards of each task and sets $Q(k)$ to one of them, drawn at random, before each choice.}
\label{alg:tscl-sft}
\begin{algorithmic}
\REQUIRE student $\theta$; tasks $k = 1, \dots, N$ with training data $\mathcal{D}_k$ and validation problems
$\mathcal{V}_k$; round length $M$; batch size $B$; teacher (Online, Window or Sampling) with policy $\pi$
\STATE $o_0(k) \leftarrow$ accuracy of $\theta$ on $\mathcal{V}_k$ for every $k$; \ $Q(k) \leftarrow 0$
\FOR{$t = 1, \dots, T$}
\STATE $a_t \leftarrow \pi(|Q|)$ \COMMENT{task mix: $\epsilon$-greedy or Boltzmann}
\FOR{$m = 1, \dots, M$}
\STATE draw $B$ examples: task $k \sim a_t$, then an example from $\mathcal{D}_k$
\STATE update $\theta$ with AdamW on their mean token loss
\ENDFOR
\STATE $o_t(k) \leftarrow$ accuracy of $\theta$ on $\mathcal{V}_k$ (greedy decoding) for every $k$
\STATE $r_t(k) \leftarrow o_t(k) - o_{t-1}(k)$
\STATE $Q(k) \leftarrow \alpha\, r_t(k) + (1 - \alpha)\, Q(k)$
\ENDFOR
\end{algorithmic}
\end{algorithm}""")


FIGURES = [   # (name, two columns?, draft caption)
    ("pomdp", False, r"""TSCL as a POMDP. The student's state $s_t$ (its weights) is hidden. The teacher chooses the task
mix $a_t$ and observes the student's score on every task, $o_t$. The reward is the change of the scores,
$r_{t+1}(k) = o_{t+1}(k) - o_t(k)$."""),
    ("batch_round", False, r"""One round of batch TSCL. The teacher turns its estimates $Q$ into a task mix $a_t$, the
student trains $M$ steps on the mixture of the tasks' data, and the teacher updates $Q$ with the change of the
validation scores. The bars are a real task mix of the Window (Boltzmann) teacher over the 5 MATH levels. Addition
(paper): $M = 10$ steps of 4{,}096 examples. MATH (ours): $M = 50$ steps of 32 examples."""),
    ("teacher_mechanisms", True, r"""How each teacher estimates learning progress, shown on the 3-digit task of an LSTM
addition run (Online $\epsilon$-greedy, seed 0). Top: the task's validation score and what each teacher uses at
round 845 (dotted line in the bottom row). Online: a moving average of the score changes with exponentially
decaying weights (fading bars). Window: the slope of the last $K$ scores. Sampling: one of the last $K$ score
changes, drawn at random (dark bar). Bottom: each
teacher's estimate, computed from this run's scores, against the slope of the learning curve (dashed,
least-squares fit over 41 rounds)."""),
    ("reproduction_task_mix", False, r"""The curriculum found by the Sampling teacher on LSTM addition (seed 0, first
7{,}500 rounds). Top: share of each number length in the training data (moving average over 150 rounds). Bottom:
validation accuracy on each number length."""),
    ("llm_teachers", True, r"""All teachers against ordinary SFT on MATH, mean of 3 seeds $\pm$ standard error.
(a) Training loss (mean token loss of each batch, moving average over 200 steps). (b) Validation loss on the 160
validation problems the teachers score, from step 0. (c) MATH-500 accuracy every 200 steps, from step 0."""),
    ("llm_teacher_view", False, r"""The Window (Boltzmann) teacher on MATH (seed 0). Top: share of each level in the
training data, changed every 50 steps. Bottom: what the teacher observes, the accuracy on the 32 validation problems
of each level."""),
    ("llm_algebra", False, r"""Training and testing on Algebra only, with the 5 levels of Algebra as tasks: accuracy on
the 124 Algebra problems of MATH-500, mean of 3 seeds $\pm$ standard error."""),
    ("ablation_start", False, r"""The student does not start from zero. MATH-500 accuracy per level of ordinary SFT
(3 seeds). The base model already solves part of every level, and 94\% of the gain of 3{,}000 steps is reached by
step 200 (dashed line)."""),
    ("ablation_frequency", False, r"""How often the teacher acts: every 10, 50, 100 or 200 steps (300, 60, 30 or 15
rounds). MATH-500 accuracy, mean of 3 seeds $\pm$ standard error. Legend: full MATH test after 3{,}000 steps."""),
    ("ablation_batch", False, r"""Batch size 32 to 256, so 1{,}600 to 12{,}800 examples per round (teacher every 50
steps). Solid: ordinary SFT. Dashed: TSCL. MATH-500 accuracy, mean of 3 seeds $\pm$ standard error. Legend: full
MATH test after 3{,}000 steps."""),
    ("ablation_tasks", False, r"""The 5 levels or the 7 subjects as the teacher's tasks. MATH-500 accuracy, mean of 3
seeds $\pm$ standard error. Legend: full MATH test after 3{,}000 steps."""),
    ("ablation_score", False, r"""The teacher's score: validation accuracy, or validation accuracy plus validation loss.
MATH-500 accuracy, mean of 3 seeds $\pm$ standard error. Legend: full MATH test after 3{,}000 steps."""),
    ("ablation_validation_size", False, r"""32, 128 or 256 validation problems per level (teacher every 100 steps). The
validation problems are removed from training, so ordinary SFT is rerun for each size. Solid: ordinary SFT. Dashed:
TSCL. MATH-500 accuracy, mean of 3 seeds $\pm$ standard error. Legend: full MATH test after 3{,}000 steps."""),
]


def figures_include():
    blocks = []
    for name, wide, caption in FIGURES:
        if name in ABLATIONS:
            caption += " The y-axis starts at 35\\%. At step 0 (the base model), MATH-500 accuracy is about 27\\%."
        environment = "figure*" if wide else "figure"
        width = "\\textwidth" if wide else "\\columnwidth"
        blocks.append(f"""\\begin{{{environment}}}[t]
\\centering
\\includegraphics[width={width}]{{figures/{name}.pdf}}
\\caption{{{caption}}}
\\label{{fig:{name.replace("_", "-")}}}
\\end{{{environment}}}""")
    write_table("figures", "% Figure environments with draft captions (needs \\usepackage{graphicx}).\n\n"
                + "\n\n".join(blocks))


OUTPUTS = {
    "pomdp": figure_pomdp, "batch_round": figure_batch_round, "teacher_mechanisms": figure_teacher_mechanisms,
    "reproduction_task_mix": figure_reproduction_task_mix, "llm_teachers": figure_llm_teachers,
    "llm_teacher_view": figure_llm_teacher_view, "llm_algebra": figure_llm_algebra,
    "ablation_start": figure_ablation_start,
    **{name: (lambda name=name: figure_ablation(name)) for name in ABLATIONS},
    "table_reproduction": table_reproduction, "table_llm_setup": table_llm_setup,
    "table_paper_vs_ours": table_paper_vs_ours, "table_llm_results": table_llm_results,
    "table_ablations": table_ablations, "table_fixed_mixtures": table_fixed_mixtures,
    "algorithm_tscl_sft": algorithm_tscl_sft, "figures": figures_include,
}

if __name__ == "__main__":
    for name in sys.argv[1:] or OUTPUTS:
        OUTPUTS[name]()
