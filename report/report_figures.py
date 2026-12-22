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
    """(a) TSCL's POMDP: actions (task mixes) change the hidden student, which emits scores; rewards are score
    changes. (b) What an ideal teacher keeps (a belief over the student) and what TSCL keeps (a running Q)."""
    width, height = COLUMN, 2.6
    figure = plt.figure(figsize=(width, height))
    axis = figure.add_axes([0, 0, 1, 1])
    axis.set_xlim(0, width)
    axis.set_ylim(0, height)
    axis.axis("off")
    axis.text(0.04, 2.5, "(a) The student as the teacher sees it", fontsize=8, color=PRIMARY_INK, va="center")
    columns = [0.36, 1.06, 1.76]
    row_action, row_state, row_score = 2.12, 1.62, 1.12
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
    for y, text in [(row_action, "action: task mix\n(the teacher's choice)"), (row_state, "student\n(hidden)"),
                    (row_score, "scores per task\n(observed)")]:
        axis.text(2.2, y, text, fontsize=7, color=SECONDARY_INK, va="center", linespacing=1.15)
    axis.text(0.62, row_score - 0.27, r"reward $r_{t+1}(k) = o_{t+1}(k) - o_t(k)$", fontsize=7, color=SECONDARY_INK,
              va="center")

    axis.text(0.04, 0.68, "(b) What the teacher keeps to choose $a_{t+1}$", fontsize=8, color=PRIMARY_INK,
              va="center")
    for y, who, source, memory, action in [
            (0.4, "ideal", "$o_{1:t},\\ a_{1:t-1}$", "belief $p(s_t \\mid o_{1:t}, a_{1:t-1})$", "$a_{t+1}$"),
            (0.12, "TSCL", "$r_{1:t}$", "$Q_t(k)$ per task, no belief", "$a_{t+1} = \\pi(|Q_t|)$")]:
        axis.text(0.04, y, who, fontsize=7.5, color=SECONDARY_INK, va="center")
        axis.text(0.87, y, source, fontsize=7.5, color=PRIMARY_INK, va="center", ha="right")
        arrow(axis, (0.9, y), (1.02, y))
        box(axis, 1.68, y, 1.3, 0.2, memory, face="#f4f4f4" if who == "TSCL" else "#eaf2fd", fontsize=7)
        arrow(axis, (2.34, y), (2.46, y))
        axis.text(2.49, y, action, fontsize=7.5, color=PRIMARY_INK, va="center")
    save(figure, "pomdp")


def figure_batch_round():
    """One round of batch TSCL: the teacher's task mix a_t sets the training distribution, the student trains M
    steps on it, every task is scored on its validation set, and the score changes are the rewards."""
    width, height = COLUMN, 2.0
    figure = plt.figure(figsize=(width, height))
    axis = figure.add_axes([0, 0, 1, 1])
    axis.set_xlim(0, width)
    axis.set_ylim(0, height)
    axis.axis("off")
    top, bottom, left, right = 1.55, 0.5, 0.62, 2.5
    box(axis, left, top, 1.08, 0.42, "teacher\n$Q(k)$ per task, policy $\\pi$", face="#fdeee5")
    box(axis, right, top, 1.36, 0.42, "student: $M$ training steps on\n$p_t(x) = \\Sigma_k\\, a_t(k)\\, p_k(x)$",
        face="#eaf2fd")
    box(axis, right, bottom, 1.36, 0.42, "validation scores\n$o_t(k)$ for every task $k$", face="#eaf2fd")
    box(axis, left, bottom, 1.08, 0.42, "reward\n$r_t(k) = o_t(k) - o_{t-1}(k)$", face="#fdeee5")
    arrow(axis, (left + 0.56, top), (right - 0.7, top))
    arrow(axis, (right, top - 0.22), (right, bottom + 0.22))
    arrow(axis, (right - 0.7, bottom), (left + 0.56, bottom))
    arrow(axis, (left, bottom + 0.22), (left, top - 0.22))
    axis.text(right + 0.06, (top + bottom) / 2, "after $M$ steps", fontsize=7, color=SECONDARY_INK, va="center")
    axis.text(left - 0.06, (top + bottom) / 2, "update $Q$", fontsize=7, color=SECONDARY_INK, va="center", ha="right",
              rotation=0)
    axis.text((left + right) / 2 + 0.02, bottom + 0.06, "$o_t$", fontsize=7.5, color=SECONDARY_INK, ha="center")
    # the action: a real task mix of the Window (Boltzmann) teacher on MATH (round 10, 5 levels)
    rounds = [record for record in read_log("tscl_window_boltzmann_every50_s0") if record["type"] == "train"]
    probs = np.array(next(record["probs"] for record in rounds if record["step"] > 500))
    inset = figure.add_axes([(left + right) / 2 / width - 0.065, (top + 0.04) / height, 0.13, 0.13])
    inset.bar(range(5), probs, color=LEVEL_COLORS, width=0.75)
    inset.set_ylim(0, max(probs) * 1.05)
    inset.axis("off")
    axis.text((left + right) / 2 + 0.02, top - 0.1, "task mix $a_t$", fontsize=7, color=SECONDARY_INK, ha="center",
              va="top")
    axis.text(width / 2, 0.12, "addition (paper): $M$ = 10 steps of 4,096 examples\nMATH (ours): $M$ = 50 steps of 32 examples",
              fontsize=6.8, color=SECONDARY_INK, ha="center", va="center", linespacing=1.3)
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
    q_value, naive = 0.0, {}
    for block_start in range(warm, end + 1, window):       # Naive: one slope per block of K rounds, then the EMA
        q_value = alpha * slope(block_start, block_start + window - 1) + (1 - alpha) * q_value
        for t in range(block_start + window, block_start + 2 * window):
            naive[t] = q_value
    estimates["Naive"] = np.array([naive.get(t, np.nan) for t in span])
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

    figure, axes = plt.subplots(2, 4, figsize=(FULL, 2.75), sharey="row",
                                gridspec_kw={"height_ratios": [1.1, 1]})
    zoom = np.arange(now - 44, now + 1)
    titles = {"Naive": "Naive: $r$ = slope of $K$ scores taken\nwith the same task mix, then $Q$",
              "Online": "Online: $r_t = o_t - o_{t-1}$,\n$Q \\leftarrow \\alpha r_t + (1-\\alpha) Q$",
              "Window": "Window: $r_t$ = slope of the last $K$\nscores, then $Q$ as in Online",
              "Sampling": "Sampling: $\\tilde r$ = one of the last $K$\nchanges, drawn at random"}
    for column, name in enumerate(["Naive", "Online", "Window", "Sampling"]):
        axis = axes[0, column]
        style(axis)
        axis.scatter(zoom, scores[zoom], s=3.5, color=SECONDARY_INK, zorder=3, linewidths=0)
        if name == "Naive":
            for block, block_end in enumerate(range(now, now - 4 * window, -window)):
                first = block_end - window + 1
                axis.axvspan(first - 0.5, block_end + 0.5, color=TEAL, alpha=0.1 if block % 2 == 0 else 0.04,
                             linewidth=0)
                fit = np.polyfit(np.arange(first, block_end + 1), scores[first:block_end + 1], 1)
                x = np.array([first, block_end])
                axis.plot(x, np.polyval(fit, x), color=TEAL, linewidth=1.3, zorder=4)
        elif name == "Online":
            for back, t in enumerate(range(now, now - 25, -1)):
                weight = (1 - alpha) ** back
                axis.plot([t, t], [scores[t - 1], scores[t]], color=TEAL, linewidth=1.4,
                          alpha=max(weight, 0.08), zorder=4, solid_capstyle="butt")
            axis.text(now - 43, 0.95, "older changes count less", transform=axis.get_xaxis_transform(),
                      fontsize=6.5, color=SECONDARY_INK, va="top")
        elif name == "Window":
            recent = np.arange(now - window + 1, now + 1)
            axis.scatter(recent, scores[recent], s=6, color=TEAL, zorder=4, linewidths=0)
            fit = np.polyfit(recent, scores[recent], 1)
            x = np.array([recent[0] - 2, recent[-1] + 1])
            axis.plot(x, np.polyval(fit, x), color=TEAL, linewidth=1.3, zorder=4)
            axis.text(now - 43, 0.95, "the window moves by one\nround every round", transform=axis.get_xaxis_transform(),
                      fontsize=6.5, color=SECONDARY_INK, va="top")
        else:
            drawn = random_generator.integers(now - window + 1, now + 1)
            for t in range(now - window + 1, now + 1):
                axis.plot([t, t], [scores[t - 1], scores[t]], color=TEAL, linewidth=2.2 if t == drawn else 1.2,
                          alpha=1.0 if t == drawn else 0.3, zorder=4, solid_capstyle="butt")
            axis.annotate("drawn", (drawn, (scores[drawn - 1] + scores[drawn]) / 2), xytext=(-22, 8),
                          textcoords="offset points", fontsize=6.5, color=PRIMARY_INK,
                          arrowprops=dict(arrowstyle="-", color=SECONDARY_INK, linewidth=0.5))
        axis.set_title(titles[name], loc="left", fontsize=7.5, color=PRIMARY_INK, pad=3, linespacing=1.2)
        axis.set_xlim(zoom[0] - 1, zoom[-1] + 1)
        axis.xaxis.set_major_locator(ticker.MultipleLocator(20))

        bottom = axes[1, column]
        style(bottom)
        bottom.plot(span, reference, color=SECONDARY_INK, linewidth=0.9, linestyle=(0, (3, 2)), zorder=3)
        bottom.plot(span, estimates[name], color=TEAL, linewidth=0.9 if name == "Sampling" else 1.1, zorder=4,
                    drawstyle="steps-post" if name == "Naive" else "default")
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


def figure_policies(run="tscl_online_boltzmann_every50_s0", round_index=5, epsilon=0.1, tau=0.01):
    """From |Q| to a task mix: epsilon-greedy and Boltzmann on the same real Q (TSCL Online on MATH, round 5)."""
    rounds = [record for record in read_log(run) if record["type"] == "round"]
    q_abs = np.abs(np.array(rounds[round_index]["Q"]))                               # (5,)
    greedy = np.full(5, epsilon / 5)
    greedy[np.argmax(q_abs)] += 1 - epsilon
    boltzmann = np.exp(q_abs / tau) / np.exp(q_abs / tau).sum()
    figure, axes = plt.subplots(1, 3, figsize=(COLUMN, 1.3))
    panels = [(q_abs, f"$|Q(k)|$ after\nround {round_index}", None),
              (greedy, f"ε-greedy\n(ε = {epsilon})", (0, 1)),
              (boltzmann, f"Boltzmann\n(τ = {tau})", (0, 1))]
    for axis, (values, title, limits) in zip(axes, panels):
        style(axis)
        axis.grid(False, axis="x")
        axis.bar(range(1, 6), values, color=LEVEL_COLORS, width=0.72)
        axis.set_xticks(range(1, 6))
        axis.set_title(title, loc="center", fontsize=7, color=PRIMARY_INK, pad=3, linespacing=1.15)
        if limits:
            axis.set_ylim(*limits)
            axis.set_yticks([0, 0.5, 1])
        label(axis, x="level $k$")
    label(axes[1], y="share $a_t(k)$")
    figure.tight_layout(pad=0.3, w_pad=0.8)
    save(figure, "policies")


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


def figure_reproduction_convergence(smooth=101):
    """Overall validation accuracy (all 9 tasks) during training, mean over the finished seeds. A run stops when it
    passes 99%; after that its last value is carried forward."""
    figure, axis = plt.subplots(figsize=(COLUMN, 2.3))
    style(axis)
    rounds = np.arange(ROUND_CAP + 1)
    for config, name, _ in REPRODUCTION:
        runs = reproduction_runs(config)
        curves = []
        for _, records, _ in runs:
            values = np.array([record["val_acc"] for record in records])
            index = np.array([record["round"] for record in records])
            curve = np.full(len(rounds), values[-1])
            curve[index] = values
            curve[:index[-1] + 1] = np.interp(rounds[:index[-1] + 1], index, values)
            curves.append(curve)
        mean = moving_average(np.mean(curves, axis=0), smooth)
        if config == "uniform":
            color, style_line = BASELINE_INK, (0, (4, 2))
        elif config == "combined":
            color, style_line = MANUAL_INK, (0, (1.2, 1.2))
        else:
            color, style_line = TEACHER_COLORS[name], "-"
        seeds_note = f" ({len(runs)} seed{'s' if len(runs) > 1 else ''})"
        axis.plot(rounds / 1000, 100 * mean, color=color, linestyle=style_line, linewidth=1.1, label=name + seeds_note)
    axis.axhline(99, color=SECONDARY_INK, linewidth=0.6, linestyle=(0, (1, 1.5)))
    axis.set_xlim(0, ROUND_CAP / 1000)
    axis.set_ylim(0, 101)
    axis.set_yticks([0, 25, 50, 75, 100])
    axis.xaxis.set_major_locator(ticker.MultipleLocator(5))
    axis.xaxis.set_major_formatter(ticker.FuncFormatter(lambda value, _: f"{value:.0f}k"))
    label(axis, x="teacher round (40,960 training examples each)", y="validation accuracy (%)")
    handles, labels = axis.get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=2, fontsize=6.5,
                  handlelength=1.8, borderaxespad=0.2, labelspacing=0.3, columnspacing=1.2)
    figure.tight_layout(pad=0.3, rect=(0, 0.23, 1, 1))
    save(figure, "reproduction_convergence")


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
def figure_llm_teachers():
    """Every teacher and ordinary SFT (3 seeds each): accuracy on training problems, on the validation problems the
    teachers observe, and on MATH-500, every 200 steps from step 0."""
    figure, axes = plt.subplots(1, 3, figsize=(FULL, 2.05))
    panels = [("train_acc", "(a) training problems", (25, 75)),
              ("val_acc", "(b) validation problems (seen by the teacher)", (25, 65)),
              ("test_acc", "(c) MATH-500", (25, 47))]
    for axis, (key, title, limits) in zip(axes, panels):
        style(axis)
        for prefix, name in LLM_TEACHERS:
            steps, mean, error = eval_curve(seeds(prefix), value=lambda record, key=key: record[key])
            color = color_of(name)
            axis.fill_between(steps, mean - error, mean + error, color=color, alpha=0.12, linewidth=0)
            axis.plot(steps, mean, color=color, linewidth=1.5 if name == "ordinary SFT" else 1.0,
                      zorder=3 if name == "ordinary SFT" else 2, label=name)
        steps_axis(axis)
        axis.set_ylim(*limits)
        panel_title(axis, title)
        label(axis, x="training step")
    label(axes[0], y="accuracy (%)")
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


def figure_ablation_start():
    """4.1: ordinary SFT, MATH-500 accuracy per level (3 seeds). The base model already solves part of every level,
    and every level gains in the first 200 steps."""
    figure, axis = plt.subplots(figsize=(COLUMN, 1.75))
    style(axis)
    names = seeds(SFT_DEFAULT)
    for level in range(1, 6):
        steps, mean, error = eval_curve(names, value=lambda record, level=level: record["test_acc_by_level"][f"L{level}"])
        axis.fill_between(steps, mean - error, mean + error, color=LEVEL_COLORS[level - 1], alpha=0.15, linewidth=0)
        axis.plot(steps, mean, color=LEVEL_COLORS[level - 1], linewidth=1.3, label=f"level {level}")
    axis.axvline(200, color=BASELINE_INK, linewidth=0.8, linestyle=(0, (3, 2)))
    share = gain_by_step(names)
    axis.text(240, 97, f"step 200: {100 * share:.0f}% of the\nfinal gain (all levels)", fontsize=6.5,
              color=SECONDARY_INK, va="top")
    steps_axis(axis)
    axis.set_ylim(0, 100)
    label(axis, x="training step", y="MATH-500 accuracy (%)")
    axis.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=7, borderaxespad=0, handlelength=1.4)
    figure.tight_layout(pad=0.3)
    save(figure, "ablation_start")


def dot(axis, x, summary, color, offset=0.0, label_text=None, marker="o"):
    mean, error, count = summary
    axis.errorbar(x + offset, mean, yerr=None if np.isnan(error) else error, fmt=marker, color=color, markersize=3.5,
                  elinewidth=0.9, capsize=1.8, label=label_text, markerfacecolor=color if count > 1 else "white",
                  markeredgewidth=0.9)


def figure_ablation_data():
    """4.2: (a) how often the teacher acts, (b) batch size. Full MATH test at step 3,000, mean of 3 seeds ±
    standard error (hollow marker: 1 seed)."""
    figure, (left, right) = plt.subplots(1, 2, figsize=(COLUMN, 1.6), gridspec_kw={"width_ratios": [1, 1.15]})
    for axis in (left, right):
        style(axis)
        axis.grid(False, axis="x")
    sft = final_summary(seeds(SFT_DEFAULT))
    left.axhspan(sft[0] - sft[1], sft[0] + sft[1], color=BASELINE_INK, alpha=0.15, linewidth=0)
    left.axhline(sft[0], color=BASELINE_INK, linewidth=0.9, label="ordinary SFT")
    every = [10, 50, 100, 200]
    for index, steps in enumerate(every):
        prefix = TSCL_DEFAULT if steps == 50 else f"tscl_online_boltzmann_every{steps}"
        dot(left, index, final_summary(seeds(prefix)), TSCL, label_text="TSCL" if index == 1 else None)
    left.set_xticks(range(4), [f"{steps}\n({3000 // steps})" for steps in every])
    left.set_xlim(-0.5, 3.5)
    left.set_ylim(40.5, 43.5)
    label(left, x="steps per round\n(rounds)", y="full MATH test (%)")
    panel_title(left, "(a) teacher frequency")
    left.legend(loc="lower left", fontsize=6.5, handlelength=1.2, borderaxespad=0.1)

    sizes = [32, 64, 128, 256]
    for name, color, offset, prefix_of in [
            ("ordinary SFT", BASELINE_INK, -0.08, lambda size: SFT_DEFAULT if size == 32 else f"sft_proportional_3000_bs{size}"),
            ("TSCL", TSCL, 0.08, lambda size: TSCL_DEFAULT if size == 32 else f"tscl_online_boltzmann_every50_bs{size}")]:
        summaries = [final_summary(seeds(prefix_of(size))) for size in sizes]
        right.plot(np.arange(4) + offset, [summary[0] for summary in summaries], color=color, linewidth=0.8)
        for index, summary in enumerate(summaries):
            dot(right, index, summary, color, offset=offset, label_text=name if index == 0 else None)
    right.set_xticks(range(4), [f"{size}\n({1600 * size // 32:,})" for size in sizes])
    right.set_xlim(-0.4, 3.4)
    right.set_ylim(41.5, 45)
    label(right, x="batch size\n(examples per round)")
    panel_title(right, "(b) batch size")
    right.legend(loc="lower right", fontsize=6.5, handlelength=1.2, borderaxespad=0.1)
    figure.tight_layout(pad=0.3, w_pad=0.6)
    save(figure, "ablation_data")


FIXED_MIXTURES = [   # runs (1,000 steps, 2 seeds), label, colour, line style
    ("fixed_easy", "easy only (levels 1-2)", LEVEL_COLORS[0], "-"),
    ("uniform", "uniform over levels", "#555555", (0, (3, 2))),
    ("fixed_hard", "hard only (levels 4-5)", LEVEL_COLORS[4], "-"),
]


def level_accuracies(prefix, count=2):
    """(seeds, 5) full-MATH-test accuracy per level, in percent."""
    return np.array([[100 * FINAL[f"{prefix}_s{seed}"]["by_level"][f"L{level}"] for level in range(1, 6)]
                     for seed in range(count)])


def figure_ablation_transfer():
    """4.3: (a) fixed level mixes (1,000 steps, 2 seeds): accuracy per test level minus ordinary SFT's. Training only
    on hard levels does as well on the easy levels; training only on easy levels loses on the hard ones.
    (b) Tasks as the 5 levels or the 7 subjects (3,000 steps, 3 seeds)."""
    figure, (left, right) = plt.subplots(1, 2, figsize=(COLUMN, 2.0), gridspec_kw={"width_ratios": [1.6, 1]})
    for axis in (left, right):
        style(axis)
    reference = level_accuracies("sft_proportional")
    left.axhline(0, color=BASELINE_INK, linewidth=0.9, label="ordinary SFT")
    for prefix, name, color, line_style in FIXED_MIXTURES:
        values = level_accuracies(prefix)
        difference = values.mean(axis=0) - reference.mean(axis=0)
        error = np.sqrt(values.var(axis=0, ddof=1) / len(values) + reference.var(axis=0, ddof=1) / len(reference))
        left.errorbar(np.arange(1, 6), difference, yerr=error, color=color, linestyle=line_style, linewidth=1.0,
                      marker="o", markersize=2.8, elinewidth=0.7, capsize=1.5, label=name)
    left.set_xticks(range(1, 6))
    left.set_xlim(0.7, 5.3)
    left.set_ylim(-6, 4)
    label(left, x="test level", y="accuracy minus\nordinary SFT (points)")
    panel_title(left, "(a) fixed level mixes")

    right.grid(False, axis="x")
    sft = final_summary(seeds(SFT_DEFAULT))
    right.axhspan(sft[0] - sft[1], sft[0] + sft[1], color=BASELINE_INK, alpha=0.15, linewidth=0)
    right.axhline(sft[0], color=BASELINE_INK, linewidth=0.9)
    right.text(1.45, sft[0] - 0.08, "ordinary\nSFT", fontsize=6, color=SECONDARY_INK, ha="right", va="top",
               linespacing=1.1)
    for index, prefix in enumerate([TSCL_DEFAULT, "tscl_online_boltzmann_every50_subject"]):
        dot(right, index, final_summary(seeds(prefix)), TSCL)
    right.set_xticks(range(2), ["5 levels", "7 subjects"])
    right.set_xlim(-0.5, 1.5)
    right.set_ylim(41, 43.5)
    label(right, x="TSCL tasks", y="full MATH test (%)")
    panel_title(right, "(b) tasks")
    handles, labels = left.get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", ncol=2, fontsize=6.5, handlelength=1.8, columnspacing=1.2,
                  labelspacing=0.3, bbox_to_anchor=(0.5, 1.0))
    figure.tight_layout(pad=0.3, w_pad=0.6, rect=(0, 0, 1, 0.84))
    save(figure, "ablation_transfer")


def round_changes(name, after=200):
    """All round-to-round changes of the teacher's per-level scores after `after` steps (points), (rounds-1, 5)."""
    rounds = [record for record in read_log(name) if record["type"] == "round" and record["step"] >= after]
    return np.diff(100 * np.array([record["scores"] for record in rounds]), axis=0)


def figure_ablation_noise():
    """4.4: (a) how much a level's validation score moves between rounds (standard deviation, after step 200) and
    its average change, for 32, 128 and 256 validation problems per level (TSCL every 100 steps, 3 seeds).
    (b) Full MATH test: TSCL against ordinary SFT trained on the same split."""
    figure, (left, right) = plt.subplots(1, 2, figsize=(COLUMN, 1.7))
    for axis in (left, right):
        style(axis)
    sizes = np.array([32, 128, 256])
    prefixes = ["tscl_online_boltzmann_every100", "tscl_online_boltzmann_every100_val128",
                "tscl_online_boltzmann_every100_val256"]
    spread, trend = [], []
    for prefix in prefixes:
        changes = np.concatenate([round_changes(name) for name in seeds(prefix)])
        spread.append(changes.std())
        trend.append(changes.mean())
    grid = np.linspace(28, 290, 100)
    left.plot(grid, spread[0] * np.sqrt(sizes[0] / grid), color=SECONDARY_INK, linewidth=0.8, linestyle=(0, (3, 2)),
              label=r"$\propto 1/\sqrt{n}$")
    left.plot(sizes, spread, "o", color=TSCL, markersize=3.5, label="standard deviation")
    left.plot(sizes, trend, "o", color=TSCL, markersize=3.5, markerfacecolor="white", markeredgewidth=0.9,
              label="average change")
    left.axhline(0, color=AXIS, linewidth=0.6)
    left.set_xscale("log", base=2)
    left.set_xticks(sizes, [str(size) for size in sizes])
    left.xaxis.set_minor_locator(ticker.NullLocator())
    left.set_ylim(-0.8, 8)
    label(left, x="validation problems\nper level $n$", y="change of a level's score\nper round (points)")
    panel_title(left, "(a) score changes")
    left.legend(loc="upper right", fontsize=6, handlelength=1.3, borderaxespad=0.1, labelspacing=0.25)

    sft_prefixes = [SFT_DEFAULT, "sft_proportional_3000_val128", "sft_proportional_3000_val256"]
    for name, color, offset, group in [("ordinary SFT", BASELINE_INK, -0.06, sft_prefixes), ("TSCL", TSCL, 0.06, prefixes)]:
        summaries = [final_summary(seeds(prefix)) for prefix in group]
        right.plot(np.arange(3) + offset, [summary[0] for summary in summaries], color=color, linewidth=0.8)
        for index, summary in enumerate(summaries):
            dot(right, index, summary, color, offset=offset, label_text=name if index == 0 else None)
    right.grid(False, axis="x")
    right.set_xticks(range(3), [str(size) for size in sizes])
    right.set_xlim(-0.4, 2.4)
    right.set_ylim(41, 43.5)
    label(right, x="validation problems\nper level $n$", y="full MATH test (%)")
    panel_title(right, "(b) final accuracy")
    right.legend(loc="upper right", fontsize=6, handlelength=1.2, borderaxespad=0.1)
    figure.tight_layout(pad=0.3, w_pad=0.8)
    save(figure, "ablation_noise")
    print(f"  noise: standard deviation {np.round(spread, 2).tolist()}, average change {np.round(trend, 2).tolist()}")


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
\caption{Batch TSCL for SFT of an LLM}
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
\STATE $r_t(k) \leftarrow o_t(k) - o_{t-1}(k)$ \COMMENT{Window: slope of the last $K$ scores}
\STATE $Q(k) \leftarrow \alpha\, r_t(k) + (1 - \alpha)\, Q(k)$ \COMMENT{Sampling: keeps the last $K$ rewards}
\ENDFOR
\end{algorithmic}
\end{algorithm}""")


FIGURES = [   # (name, two columns?, draft caption)
    ("pomdp", False, r"""(a) TSCL as a POMDP. The student's state $s_t$ (its weights) is hidden. The teacher chooses the
task mix $a_t$ and observes the student's score on every task, $o_t$. The reward is the change of the scores.
(b) An ideal teacher would keep a belief over the student's state. TSCL keeps only an estimate $Q_t(k)$ of each
task's learning progress."""),
    ("batch_round", False, r"""One round of batch TSCL. The teacher turns its estimates $Q$ into a task mix $a_t$, the
student trains $M$ steps on the mixture of the tasks' data, and the teacher updates $Q$ with the change of the
validation scores. The bars are a real task mix of the Window (Boltzmann) teacher over the 5 MATH levels."""),
    ("teacher_mechanisms", True, r"""How each teacher estimates learning progress, shown on the 3-digit task of an LSTM
addition run (Online $\epsilon$-greedy, seed 0). Top: the task's validation score and what each teacher uses at
round 845 (dotted line in the bottom row). Bottom: each teacher's estimate, computed from this run's scores, against
the slope of the learning curve (dashed, least-squares fit over 41 rounds)."""),
    ("policies", False, r"""From learning progress to sampling probabilities, for the $|Q|$ of the Online teacher after
round 5 of a MATH run. $\epsilon$-greedy gives $\epsilon/N$ to every task and the remaining $1-\epsilon$ to the task
with the largest $|Q|$. Boltzmann samples in proportion to $\exp(|Q(k)|/\tau)$."""),
    ("reproduction_convergence", False, r"""Our reproduction on LSTM addition: validation accuracy over all 9 tasks,
mean over seeds, moving average over 101 rounds. A run stops when it reaches 99\% (dotted line), and its last value
is carried forward."""),
    ("reproduction_task_mix", False, r"""The curriculum found by the Sampling teacher on LSTM addition (seed 0, first
7{,}500 rounds). Top: share of each number length in the training data (moving average over 150 rounds). Bottom:
validation accuracy on each number length."""),
    ("llm_teachers", True, r"""All teachers against ordinary SFT on MATH, mean of 3 seeds $\pm$ standard error, every 200
steps from the base model (step 0). (a) 160 training problems (32 per level). (b) The 160 validation problems the
teachers score. (c) MATH-500."""),
    ("llm_teacher_view", False, r"""The Window (Boltzmann) teacher on MATH (seed 0). Top: share of each level in the
training data, changed every 50 steps. Bottom: what the teacher observes, the accuracy on the 32 validation problems
of each level."""),
    ("llm_algebra", False, r"""Training and testing on Algebra only, with the 5 levels of Algebra as tasks: accuracy on
the 124 Algebra problems of MATH-500, mean of 3 seeds $\pm$ standard error."""),
    ("ablation_start", False, r"""The student does not start from zero. MATH-500 accuracy per level of ordinary SFT
(3 seeds). The base model already solves part of every level, and most of the gain of 3{,}000 steps is reached by
step 200 (dashed line)."""),
    ("ablation_data", False, r"""The teacher sees few rounds. Full MATH test after 3{,}000 steps, mean of 3 seeds $\pm$
standard error (hollow marker: 1 seed). (a) TSCL with the teacher acting every 10 to 200 steps (300 to 15 rounds);
the band is ordinary SFT. (b) Larger batches, so more examples per round."""),
    ("ablation_transfer", False, r"""Levels are not separate tasks. (a) Fixed mixes of levels (1{,}000 steps, 2 seeds):
accuracy per test level minus ordinary SFT. Training only on levels 4--5 stays within about 1 point of ordinary SFT
on levels 1--2, while training only on levels 1--2 loses 3 to 4 points on levels 3--4. (b) TSCL with the 7 subjects
as tasks instead of the 5 levels (3 seeds; the band is ordinary SFT)."""),
    ("ablation_noise", False, r"""Accuracy is a noisy signal (TSCL Online Boltzmann, teacher every 100 steps, 3 seeds).
(a) Standard deviation and average of the change of a level's validation score between rounds, after step 200,
against the number of validation problems per level $n$. The dashed line falls as $1/\sqrt{n}$. (b) Full MATH test
after 3{,}000 steps. Ordinary SFT is trained on the same split (the validation problems are removed from training)."""),
]


def figures_include():
    blocks = []
    for name, wide, caption in FIGURES:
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
    "policies": figure_policies, "reproduction_convergence": figure_reproduction_convergence,
    "reproduction_task_mix": figure_reproduction_task_mix, "llm_teachers": figure_llm_teachers,
    "llm_teacher_view": figure_llm_teacher_view, "llm_algebra": figure_llm_algebra,
    "ablation_start": figure_ablation_start, "ablation_data": figure_ablation_data,
    "ablation_transfer": figure_ablation_transfer, "ablation_noise": figure_ablation_noise,
    "table_reproduction": table_reproduction, "table_llm_setup": table_llm_setup,
    "table_paper_vs_ours": table_paper_vs_ours, "table_llm_results": table_llm_results,
    "table_ablations": table_ablations, "table_fixed_mixtures": table_fixed_mixtures,
    "algorithm_tscl_sft": algorithm_tscl_sft, "figures": figures_include,
}

if __name__ == "__main__":
    for name in sys.argv[1:] or OUTPUTS:
        OUTPUTS[name]()
