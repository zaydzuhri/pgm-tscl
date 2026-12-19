"""Build the A1 landscape poster as a draw.io file (poster/poster.drawio), with the figures embedded as SVG.

  uv run poster/build_poster.py        # writes poster/poster.drawio (and the figures in poster/figures/)
  poster/render.sh                     # draw.io -> poster/poster.pdf and poster/poster.png

Every text block, box and the graphical-model diagram are ordinary draw.io shapes, so they can be edited in
draw.io. The plots are SVG images made by poster_figures.py from the run logs; rerun this script to refresh them.
Positions are in draw.io units: 100 per inch on paper, so A1 landscape (841 x 594 mm) is 3311 x 2339.

Layout: blocks are placed top to bottom in 5 columns. Text heights are measured with the Lato font files, and at
the end each column's leftover space is spread over the gaps between its blocks, so all columns end at the bottom.
"""
import base64
import functools
import html
import os
import re
import sys

from PIL import ImageFont

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import poster_figures   # noqa: E402

PAGE_WIDTH, PAGE_HEIGHT = 3311, 2339
MARGIN, GAP, COLUMNS = 60, 44, 5
COLUMN_WIDTH = (PAGE_WIDTH - 2 * MARGIN - (COLUMNS - 1) * GAP) / COLUMNS
COLUMN_X = [MARGIN + index * (COLUMN_WIDTH + GAP) for index in range(COLUMNS)]
BODY_TOP, BODY_BOTTOM = 410, PAGE_HEIGHT - 50

# Theme: one hue per section (text uses the darker steps), deep indigo to violet for the banner, light tints of
# each hue for panels.
INDIGO, VIOLET = "#2b2d6e", "#6a4ce2"
SECTION_COLORS = {"1": ("#5b3fd0", "#f1eefc"), "2": ("#0b8268", "#e5f5f1"),
                  "3": ("#1f6fcf", "#eaf2fc"), "4": ("#d0541f", "#fdf0e6")}
HIGHLIGHT, HIGHLIGHT_BAR, HIGHLIGHT_TEXT = "#fff4d6", "#f2a600", "#8a5a00"
INK, SECONDARY, RULE = "#1a1a1a", "#555555", "#d5d9e0"
FONT = "fontFamily=Lato;fontSource=https%3A%2F%2Ffonts.googleapis.com%2Fcss%3Ffamily%3DLato;"
BODY, SMALL, CARD_TITLE, SECTION_TITLE = 29, 24, 30, 44
LINE_HEIGHT = 1.2            # draw.io's line height for HTML labels
FONT_FILES = {False: "/usr/share/fonts/truetype/lato/Lato-Regular.ttf",
              True: "/usr/share/fonts/truetype/lato/Lato-Bold.ttf"}


# ----------------------------------------------------------------------------- measuring text
@functools.lru_cache(maxsize=None)
def font(size, bold):
    return ImageFont.truetype(FONT_FILES[bold], round(size))


def math_as_text(latex):
    """A plain string about as wide as the rendered inline math."""
    latex = re.sub(r"\\(mid)", "|", latex)
    latex = re.sub(r"\\(alpha|tau|propto|exp|left|right|,)", lambda match: {"exp": "exp"}.get(match.group(1), "a"),
                   latex)
    latex = re.sub(r"[_^{}\\]", "", latex)
    return latex


def text_lines(value, width, size, bold=False):
    """Line count and whether each line holds math, for HTML text wrapped at `width` (like the browser does)."""
    value = value.replace("<br>", "\n")
    lines = []
    for paragraph in value.split("\n"):
        # Inline math is one unbreakable word; tags are dropped (bold parts are measured as bold).
        tokens = re.findall(r"\\\(.*?\\\)|<b>.*?</b>|[^\s]+", paragraph)
        words = []
        for token in tokens:
            if token.startswith("\\("):
                words.append((math_as_text(token[2:-2]), True, True))
            elif token.startswith("<b>"):
                words += [(word, True, False) for word in html.unescape(re.sub(r"<[^>]+>", "", token)).split()]
            else:
                words.append((html.unescape(re.sub(r"<[^>]+>", "", token)), bold, False))
        line_width, has_math, started = 0.0, False, False
        space = font(size, bold).getlength(" ")
        for word, word_bold, is_math in words:
            word_width = font(size * (1.12 if is_math else 1), word_bold).getlength(word)
            if is_math:   # MathJax puts space around relations and binary operators
                word_width += 0.55 * size * sum(word.count(operator) for operator in "=-+|")
            if started and line_width + space + word_width > width:   # no kerning here, so a bit wider than the browser
                lines.append(has_math)
                line_width, has_math = word_width, is_math
            else:
                line_width += (space if started else 0) + word_width
                has_math = has_math or is_math
            started = True
        lines.append(has_math)
    return lines


def text_height(value, width, size, bold=False):
    lines = text_lines(value, width, size, bold)
    return len(lines) * size * LINE_HEIGHT + sum(lines) * size * 0.25   # math with subscripts makes a line taller


def plain(text):
    text = re.sub(r"\\\((.*?)\\\)", " x ", text)
    return html.unescape(re.sub(r"<[^>]+>", " ", text))


# ----------------------------------------------------------------------------- draw.io cells
class Poster:
    def __init__(self):
        self.cells = []          # dicts; vertices have a geometry, edges follow their source and target
        self.next_id = 2
        self.words = 0

    def _new_id(self):
        self.next_id += 1
        return f"c{self.next_id - 1}"

    def add(self, value, style, x, y, width, height, index=None):
        cell = {"id": self._new_id(), "value": value, "style": style, "x": x, "y": y, "width": width,
                "height": height}
        self.cells.insert(len(self.cells) if index is None else index, cell)
        return cell["id"]

    def edge(self, source, target, color):
        self.cells.append({"id": self._new_id(), "edge": True, "source": source, "target": target,
                           "style": f"endArrow=block;endFill=1;endSize=8;strokeColor={color};strokeWidth=3;html=1;"})

    def text(self, value, x, y, width, height, size=BODY, color=INK, bold=False, align="left", valign="top",
             count=True):
        if count:
            self.words += len(plain(value).split())
        style = (f"text;html=1;whiteSpace=wrap;{FONT}fontSize={size};fontColor={color};align={align};"
                 f"verticalAlign={valign};spacing=0;overflow=visible;{'fontStyle=1;' if bold else ''}")
        return self.add(value, style, x, y, width, height)

    def box(self, x, y, width, height, fill, index=None):
        """A filled rectangle. With `index`, it is inserted under the cells added since that index."""
        return self.add("", f"rounded=0;whiteSpace=wrap;html=1;fillColor={fill};strokeColor=none;",
                        x, y, width, height, index)

    def image(self, svg, x, y, width, height):
        encoded = base64.b64encode(svg).decode()
        return self.add("", f"shape=image;imageAspect=0;aspect=fixed;image=data:image/svg+xml,{encoded};",
                        x, y, width, height)

    def placeholder(self, label, x, y, width, height):
        return self.add(label, f"rounded=0;whiteSpace=wrap;html=1;fillColor=#d9d9d9;strokeColor=#9a9a9a;dashed=1;"
                               f"{FONT}fontSize={SMALL};fontColor={SECONDARY};", x, y, width, height)

    def shift(self, start, end, delta):
        for cell in self.cells[start:end]:
            if not cell.get("edge"):
                cell["y"] += delta

    def xml(self):
        rows = []
        for cell in self.cells:
            if cell.get("edge"):
                rows.append(f'<mxCell id="{cell["id"]}" style="{cell["style"]}" edge="1" parent="1" '
                            f'source="{cell["source"]}" target="{cell["target"]}">'
                            f'<mxGeometry relative="1" as="geometry"/></mxCell>')
            else:
                rows.append(f'<mxCell id="{cell["id"]}" value="{html.escape(cell["value"], quote=True)}" '
                            f'style="{cell["style"]}" vertex="1" parent="1"><mxGeometry x="{cell["x"]:.1f}" '
                            f'y="{cell["y"]:.1f}" width="{cell["width"]:.1f}" height="{cell["height"]:.1f}" '
                            f'as="geometry"/></mxCell>')
        body = "\n".join(rows)
        return (f'<mxfile host="drawio"><diagram name="Poster" id="poster">'
                f'<mxGraphModel dx="0" dy="0" grid="0" gridSize="10" guides="1" tooltips="1" connect="1" arrows="1" '
                f'fold="1" page="1" pageScale="1" pageWidth="{PAGE_WIDTH}" pageHeight="{PAGE_HEIGHT}" math="1" '
                f'shadow="0"><root><mxCell id="0"/><mxCell id="1" parent="0"/>\n{body}\n</root></mxGraphModel>'
                f'</diagram></mxfile>\n')


class Column:
    """Places blocks top to bottom. A gap of at least 12 after a block is a place where `justify` may add space."""

    def __init__(self, poster, x, width, y=BODY_TOP, color=INK):
        self.poster, self.x, self.width, self.y, self.color = poster, x, width, y, color
        self.breaks = []     # cell indices where a new group of blocks starts
        self.last = len(poster.cells)

    def _after(self, after):
        self.y += after
        self.last = len(self.poster.cells)          # this column's cells end here (columns are built one by one)
        if after >= 12:
            self.breaks.append(self.last)

    def justify(self, bottom=BODY_BOTTOM):
        """Spread the space left above `bottom` evenly over the gaps between groups. Returns the leftover."""
        breaks = [index for index in self.breaks if index < self.last]
        extra = bottom - self.y
        if extra > 0 and breaks:
            for number, start in enumerate(breaks):  # the group after the k-th gap moves down k shares
                end = breaks[number + 1] if number + 1 < len(breaks) else self.last
                self.poster.shift(start, end, extra * (number + 1) / len(breaks))
        return extra

    def space(self, height, after=0):
        self.y += height
        self._after(after)

    def section(self, number, title, width=None):
        color = SECTION_COLORS[number][0]
        width = width or self.width
        self.poster.text(f'{number}&nbsp;&nbsp;{title}', self.x, self.y, width, 54, size=SECTION_TITLE,
                         color=color, bold=True)
        self.poster.box(self.x, self.y + 60, width, 5, color)
        self.y += 82
        self.color = color

    def heading(self, title, size=27, color=None, after=6):
        height = text_height(title, self.width, size, bold=True)
        self.poster.text(title, self.x, self.y, self.width, height, size=size, color=color or self.color, bold=True)
        self.y += height
        self._after(after)

    def paragraph(self, value, size=BODY, color=INK, after=18, align="left"):
        height = text_height(value, self.width, size)
        self.poster.text(value, self.x, self.y, self.width, height, size=size, color=color, align=align)
        self.y += height
        self._after(after)

    def bullets(self, items, size=BODY, after=18, indent=28, bullet_color=None):
        for item in items:
            height = text_height(item, self.width - indent, size)
            self.poster.text("●", self.x + 2, self.y + size * 0.24, indent, size, size=round(size * 0.6),
                             color=bullet_color or self.color, count=False)
            self.poster.text(item, self.x + indent, self.y, self.width - indent, height, size=size)
            self.y += height + 8
        self.y -= 8
        self._after(after)

    def figure(self, name, figures, after=14):
        svg, width_inches, height_inches = figures[name]
        height = self.width * height_inches / width_inches
        self.poster.image(svg, self.x, self.y, self.width, height)
        self.y += height
        self._after(after)

    def placeholder(self, label, height, after=14):
        self.poster.placeholder(label, self.x, self.y, self.width, height)
        self.y += height
        self._after(after)

    def table(self, rows, key_width=150, size=25, after=18):
        self.poster.box(self.x, self.y, self.width, 3, self.color)
        self.y += 3
        for key, value in rows:
            height = text_height(value, self.width - key_width - 10, size)
            self.poster.text(key, self.x + 8, self.y + 8, key_width, height, size=size, color=self.color, bold=True)
            self.poster.text(value, self.x + key_width, self.y + 8, self.width - key_width - 10, height, size=size)
            self.y += height + 16
            self.poster.box(self.x, self.y - 2, self.width, 2, RULE)
        self._after(after)

    def panel(self, fill, build, pad=22, bar=None, after=18):
        """Draw `build(inner_column)` inside a tinted box, with an optional colored bar on the left."""
        start = len(self.poster.cells)
        bar_width = 8 if bar else 0
        inner = Column(self.poster, self.x + pad + bar_width, self.width - 2 * pad - bar_width, self.y + pad,
                       color=self.color)
        build(inner)
        bottom = inner.y + pad
        self.poster.box(self.x, self.y, self.width, bottom - self.y, fill, index=start)
        if bar:
            self.poster.box(self.x, self.y, bar_width, bottom - self.y, bar, index=start + 1)
        self.y = bottom
        self._after(after)


# ----------------------------------------------------------------------------- poster parts
def header(poster):
    poster.placeholder("University logo", MARGIN, 48, 290, 150)
    poster.placeholder("QR code", PAGE_WIDTH - MARGIN - 160, 40, 160, 160)
    poster.text(f'<span style="color:{SECTION_COLORS["1"][0]}">Teacher-Student</span> Curriculum Learning for '
                f'<span style="color:{SECTION_COLORS["3"][0]}">LLM Fine-Tuning</span>', 400, 30, PAGE_WIDTH - 800,
                100, size=84, color=INDIGO, bold=True, align="center")
    poster.text("Yanis Chikhar, Zayd Zuhri, Kawther Aarizou, Aya El Mir", 400, 136, PAGE_WIDTH - 800, 50,
                size=40, color=INK, align="center")
    poster.text("Université de Montréal · IFT6269 Probabilistic Graphical Models · Fall 2026", 400, 192,
                PAGE_WIDTH - 800, 40, size=30, color=SECONDARY, align="center")
    poster.add("", f"rounded=0;whiteSpace=wrap;html=1;fillColor={INDIGO};gradientColor={VIOLET};"
                   f"gradientDirection=east;strokeColor=none;", 0, 258, PAGE_WIDTH, 108)
    poster.text("We test Teacher-Student Curriculum Learning (TSCL) on LLM fine-tuning. It works for an LSTM "
                "learning addition from scratch, but no TSCL teacher beats ordinary SFT on MATH.",
                MARGIN, 258, PAGE_WIDTH - 2 * MARGIN, 108, size=38, color="#ffffff", align="center",
                valign="middle")


def graphical_model(poster, x, y, width):
    """The TSCL POMDP unrolled over three rounds: actions a, hidden student s, observed scores o, rewards r.
    Returns its height."""
    purple, blue, orange = SECTION_COLORS["1"][0], "#1f6fcf", "#e8622a"
    centers = [x + width * fraction for fraction in (0.1, 0.38, 0.66)]
    node = 80
    shape = {
        "a": f"rounded=0;whiteSpace=wrap;html=1;fillColor=#ffffff;strokeColor={purple};strokeWidth=3;{FONT}fontSize=28;",
        "s": f"ellipse;whiteSpace=wrap;html=1;fillColor=#ffffff;strokeColor={INDIGO};strokeWidth=3;{FONT}fontSize=28;",
        "o": f"ellipse;whiteSpace=wrap;html=1;fillColor=#cfe1f7;strokeColor={blue};strokeWidth=3;{FONT}fontSize=28;",
        "r": f"rhombus;whiteSpace=wrap;html=1;fillColor=#fde3cf;strokeColor={orange};strokeWidth=3;{FONT}fontSize=24;",
    }
    rows = {"a": y + 14, "s": y + 160, "o": y + 306}
    subscripts = ["t", "t+1", "t+2"]
    ids = {}
    for column, (center, subscript) in enumerate(zip(centers, subscripts)):
        for kind in ("a", "s", "o"):
            ids[kind, column] = poster.add(f"\\({kind}_{{{subscript}}}\\)", shape[kind], center - node / 2,
                                           rows[kind], node, node)
    for column in range(2):                      # each reward compares two consecutive observations
        middle = (centers[column] + centers[column + 1]) / 2
        ids["r", column] = poster.add(f"\\(r_{{{subscripts[column + 1]}}}\\)", shape["r"], middle - 41,
                                      rows["o"] - 1, 82, 82)
    for column in range(3):
        poster.edge(ids["s", column], ids["o", column], INDIGO)
    for column in range(2):
        poster.edge(ids["s", column], ids["s", column + 1], INDIGO)
        poster.edge(ids["a", column], ids["s", column + 1], purple)
        poster.edge(ids["o", column], ids["r", column], orange)
        poster.edge(ids["o", column + 1], ids["r", column], orange)
    for kind, label, color in [("a", "teacher's action", purple), ("s", "student (hidden)", INDIGO),
                               ("o", "scores (observed)", blue)]:
        poster.text(label, centers[2] + 56, rows[kind] + 18, 175, 40, size=SMALL, color=color, bold=True,
                    count=False)
    return 410


def build(figures):
    poster = Poster()
    header(poster)
    columns = []

    # ------------------------------------------------------------------ 1. TSCL as a POMDP (column 1)
    column = Column(poster, COLUMN_X[0], COLUMN_WIDTH)
    column.section("1", "TSCL as a POMDP")
    column.paragraph("A teacher chooses which tasks the student trains on, so that it learns faster than with a "
                     "fixed or random order (Matiisen et al., 2017).")
    column.space(graphical_model(poster, column.x, column.y, COLUMN_WIDTH), after=12)
    column.table([
        ("Hidden state", "the student's weights \\(s_t\\)"),
        ("Action", "the mix of tasks \\(a_t\\) for the next round"),
        ("Observation", "noisy validation scores \\(o_t\\)"),
        ("Reward", "score improvement \\(r_t = o_t - o_{t-1}\\)"),
    ], key_width=180, size=27)
    column.bullets([
        "Without actions, this is an HMM.",
        "An ideal teacher keeps a belief \\(p(s_t \\mid o_{1:t}, a_{1:t-1})\\) and updates it by filtering, as in "
        "the forward algorithm.",
        "TSCL's teachers do not keep a belief. They use bandit rules on score changes, an approximate solution of "
        "the POMDP. TSCL Online, for each task \\(k\\):",
    ], after=6)
    column.paragraph("\\(Q_{t+1}(k) = \\alpha\\, r_t(k) + (1-\\alpha)\\, Q_t(k)\\)<br>"
                     "\\(a_t(k) \\propto \\exp\\left(|Q_t(k)|/\\tau\\right)\\)", size=33, align="center", after=24)

    def assumptions(inner):
        inner.heading("Hidden assumptions", color=HIGHLIGHT_TEXT, size=CARD_TITLE)
        inner.paragraph("TSCL's rules only work if:", size=30, after=4)
        inner.bullets(["the scores are reliable (low noise),", "training on a task helps mostly that task,",
                       "the student starts from zero."], size=30, after=10, bullet_color=HIGHLIGHT_BAR)
        inner.paragraph("All three hold in the paper (LSTM, addition). <b>Do they hold for an LLM fine-tuned on "
                        "math?</b>", size=30, after=0)
    column.panel(HIGHLIGHT, assumptions, bar=HIGHLIGHT_BAR, after=0)
    columns.append(column)

    # ------------------------------------------------------------------ 2. Reproduction (column 2)
    column = Column(poster, COLUMN_X[1], COLUMN_WIDTH)
    column.section("2", "Reproduction of TSCL")
    column.bullets([
        "Task \\(k\\): add two numbers of up to \\(k\\) digits (\\(k\\) = 1 to 9). An LSTM encoder-decoder is "
        "trained from scratch.",
        "One round: 40,960 training problems, then the teacher sees the accuracy on ~455 validation problems "
        "per task.",
    ])
    column.figure("reproduction_rounds", figures)
    column.heading("Task mix and accuracy per task: Sampling teacher on \\(r\\) instead of \\(|r|\\), seed 0, "
                   "first 7,500 rounds", size=24, after=2)
    column.figure("reproduction_distribution", figures, after=8)
    column.paragraph("All TSCL teachers solve the task in 4,900 to 7,700 rounds on average, close to the paper. "
                     "Uniform sampling does not. The teacher moves from short to long numbers, one length at a "
                     "time.", after=30)

    # ------------------------------------------------------------------ 3. LLM SFT (columns 2 and 3)
    column.section("3", "TSCL for LLM SFT on MATH")
    column.bullets([
        "Tasks: the 5 MATH difficulty levels.",
        "Every 50 steps, TSCL Online (Boltzmann) sees the accuracy on 32 held-out problems per level and sets "
        "the mix of levels.",
        "Baseline: ordinary SFT, the same data in random order.",
    ], after=0)
    columns.append(column)
    column = Column(poster, COLUMN_X[2], COLUMN_WIDTH, color=SECTION_COLORS["3"][0])
    column.heading("Setup", size=CARD_TITLE, after=4)
    column.table([
        ("Model", "Qwen3-0.6B-Base, plain prompt"),
        ("Data", "DART-Math pool: 1.6M solutions of the 7,500 MATH training problems"),
        ("SFT", "3,000 steps × 32 examples, lr 1e-5, cosine schedule, 20% warmup"),
        ("Test", "MATH-500 every 200 steps, full MATH test (5,000) at the end"),
    ], key_width=100)
    column.heading("Test accuracy, all subjects (3 seeds)", after=2)
    column.figure("sft_all", figures, after=2)
    column.paragraph("Final, full MATH test: TSCL 42.0%, ordinary SFT 42.3%.", size=SMALL, color=SECONDARY)
    column.heading("What the teacher chooses (seed 1)", after=2)
    column.figure("teacher_distribution", figures, after=4)
    column.heading("What the teacher sees: accuracy on 32 problems per level", after=2)
    column.figure("validation_per_level", figures, after=2)
    column.paragraph("The teacher does not go from easy to hard levels. Its mix changes every round, and after "
                     "step 200 the scores change less than their noise.", size=SMALL, color=SECONDARY)
    column.heading("Algebra only (1 seed each)", after=2)
    column.figure("algebra", figures, after=2)
    column.paragraph("Algebra training data and test problems only, with TSCL Window. The curves cross many times. "
                     "With 124 test problems, the standard error is about 4.4 points.", size=SMALL,
                     color=SECONDARY, after=0)
    columns.append(column)

    # ------------------------------------------------------------------ 4. Interpretation (columns 4 and 5)
    title = Column(poster, COLUMN_X[3], 2 * COLUMN_WIDTH + GAP)
    title.section("4", "Why TSCL does not help here")
    color, tint = SECTION_COLORS["4"]

    def card(column, title, argument, figure_name, result, subtitle=None, second_figure=None, placeholder=None):
        def content(inner):
            inner.heading(title, size=CARD_TITLE)
            inner.bullets(argument, size=28, after=8)
            if subtitle:
                inner.heading(subtitle, size=SMALL, color=SECONDARY, after=2)
            for name in [figure_name, second_figure]:
                if name is None:
                    continue
                if name in figures:
                    inner.figure(name, figures, after=6)
                else:
                    inner.placeholder(placeholder, inner.width * 3.35 / 5.63, after=6)
            inner.paragraph(f"<b>{result}</b>", size=28, color=color, after=0)
        column.panel(tint, content, after=26)

    left = Column(poster, COLUMN_X[3], COLUMN_WIDTH, y=title.y, color=color)
    right = Column(poster, COLUMN_X[4], COLUMN_WIDTH, y=title.y, color=color)
    card(left, "4.1  The student does not start from zero", [
        "The LSTM starts from random weights and only learns long numbers after short ones.",
        "The LLM already knows math. 94% of the SFT gain on MATH-500 comes in the first 200 steps, on all levels "
        "at once.",
    ], "fixed_mixtures", "All mixes except easy-only end within 0.4 points of each other, so a curriculum has "
                         "little room to help.", subtitle="Fixed mixes of levels, 1,000 steps, 2 seeds")
    card(left, "4.3  Levels are not separate tasks", [
        "In addition, k-digit sums need (k−1)-digit sums first. MATH levels share most skills, so training on "
        "any level helps all levels.",
        "Ablation: the 7 subjects as tasks instead of the 5 levels.",
    ], "ablation_buckets", "Subjects 42.4%, levels 42.0%, ordinary SFT 42.3%.")

    def conclusion(inner):
        inner.paragraph("<b>Conclusion.</b> TSCL relies on reliable scores, separate tasks and a student that starts "
                        "from zero. These hold for LSTM addition but not for LLM SFT on MATH. Every TSCL variant "
                        "in our ablations ends within 0.5 points of ordinary SFT.", size=28, color="#ffffff",
                        after=10)
        inner.paragraph("Matiisen et al. (2017) Teacher-Student Curriculum Learning · Hendrycks et al. (2021) "
                        "MATH · Tong et al. (2024) DART-Math · Qwen Team (2025) Qwen3", size=18, color="#d9d6f5",
                        after=0)
    left.panel(INDIGO, conclusion, after=0)
    card(right, "4.2  The original teacher saw more data", [
        "Per round, the LSTM teacher had 40,960 training problems and ~455 validation problems per task. Ours: "
        "1,600 examples and 32 problems per level.",
        "Ablations: how often the teacher acts (top) and the batch size (bottom).",
    ], "ablation_frequency", "Neither changes the result. At batch 64, TSCL reaches 43.2% and SFT 43.3%.",
        second_figure="ablation_batch", placeholder="Batch-size ablation (32 / 64 / 128)<br>"
                                                     "batch-128 TSCL runs still training")
    card(right, "4.4  Accuracy is a noisy signal", [
        "Between rounds, accuracy on 32 problems changes with a standard deviation of 6.2 points. The real gain "
        "is about 0.15 points per round.",
        "Ablation: add the validation loss, a much less noisy signal, to the score.",
    ], "ablation_score", "Accuracy + loss 41.8%, accuracy only 42.0%.")
    right.y -= 26
    columns += [left, right]

    for number, column in enumerate(columns, start=1):
        leftover = column.justify()
        print(f"column {number}: {leftover:+.0f} units left before justifying{'  OVERFLOW' if leftover < 0 else ''}")
    print(f"about {poster.words} words")
    return poster


if __name__ == "__main__":
    figures = poster_figures.all_figures()
    poster = build(figures)
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "poster.drawio")
    open(path, "w").write(poster.xml())
    print("wrote", path)
