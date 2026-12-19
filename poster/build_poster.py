"""Build the A1 landscape poster as a draw.io file (poster/poster.drawio), with the figures embedded as SVG.

  uv run poster/build_poster.py        # writes poster/poster.drawio (and the figures in poster/figures/)
  uv run poster/build_poster.py algebra   # redraw only the named figures, reuse the saved SVGs of the others
  poster/render.sh                     # draw.io -> poster/poster.pdf and poster/poster.png

Every text block, box and the graphical-model diagram are ordinary draw.io shapes, so they can be edited in
draw.io. The plots are SVG images made by poster_figures.py from the run logs; rerun this script to refresh them.
Positions are in draw.io units: 100 per inch on paper, so A1 landscape (841 x 594 mm) is 3311 x 2339.

Layout: 4 columns, narrow-wide-wide-narrow (section 1 | section 2 and the start of 3 | section 3 | section 4 and the
conclusion). Blocks are placed top to bottom; text heights are measured with the Lato font files, and at the end
each column's leftover space is spread over the gaps between its blocks, so all columns end at the bottom.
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
MARGIN, GAP = 60, 50
NARROW = 650
WIDE = (PAGE_WIDTH - 2 * MARGIN - 3 * GAP - 2 * NARROW) / 2          # 870.5
COLUMN_WIDTHS = [NARROW, WIDE, WIDE, NARROW]
COLUMN_X = [MARGIN + sum(COLUMN_WIDTHS[:index]) + index * GAP for index in range(4)]
BODY_TOP, BODY_BOTTOM = 372, PAGE_HEIGHT - 50
LOGO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets/mila_logo.svg")

# Theme: Mila purple for the header and section 1, then one hue per section (teal, blue, orange); text uses the
# darker steps and panels the light tints.
PURPLE, DEEP_PURPLE = "#6f3ba8", "#3a1d5e"
INDIGO = "#2b2d6e"
SECTION_COLORS = {"1": (PURPLE, "#f3eef9"), "2": ("#0b8268", "#e5f5f1"),
                  "3": ("#1f6fcf", "#eaf2fc"), "4": ("#cf541f", "#fdf0e6")}
HIGHLIGHT, HIGHLIGHT_BAR, HIGHLIGHT_TEXT = "#fff4d6", "#f2a600", "#8a5a00"
INK, SECONDARY, RULE = "#1a1a1a", "#555555", "#d5d9e0"
FONT = "fontFamily=Lato;fontSource=https%3A%2F%2Ffonts.googleapis.com%2Fcss%3Ffamily%3DLato;"
BODY, SMALL, CARD_TITLE, SECTION_TITLE = 29, 24, 30, 44
LINE_HEIGHT = 1.2            # draw.io's line height for HTML labels
FONT_FILES = {False: "/usr/share/fonts/truetype/lato/Lato-Regular.ttf",
              True: "/usr/share/fonts/truetype/lato/Lato-Bold.ttf"}


# ----------------------------------------------------------------------------- measuring text
ORPHANS = []   # single words on the last line of a wrapped paragraph, reported after the build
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
    value = re.sub(r"</?span[^>]*>", "", value.replace("<br>", "\n"))   # spans only change colour or wrapping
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
        line_width, has_math, started, line_words, line_count = 0.0, False, False, [], 0
        space = font(size, bold).getlength(" ")
        for word, word_bold, is_math in words:
            word_width = font(size * (1.12 if is_math else 1), word_bold).getlength(word)
            if is_math:   # MathJax puts space around relations and binary operators
                word_width += 0.45 * size * sum(word.count(operator) for operator in "=-+|")
            if started and line_width + space + word_width > width:   # no kerning here, so a bit wider than the browser
                lines.append(has_math)
                line_count += 1
                line_width, has_math, line_words = word_width, is_math, [word]
            else:
                line_width += (space if started else 0) + word_width
                has_math = has_math or is_math
                line_words.append(word)
            started = True
        lines.append(has_math)
        if line_count and len(line_words) == 1:
            ORPHANS.append(f"'{line_words[0]}' alone on the last line of: {paragraph[:70]}")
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
        if len(text_lines(f"{number}  {title}", width, SECTION_TITLE, bold=True)) > 1:
            print(f"WARNING: section title '{title}' wraps")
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
    logo_height = 118
    logo_width = logo_height * 169.82 / 50.02          # the logo's view box
    poster.add("", f"shape=image;imageAspect=0;aspect=fixed;image=data:image/svg+xml,"
                   f"{base64.b64encode(open(LOGO, 'rb').read()).decode()};", MARGIN, 52, logo_width, logo_height)
    poster.text(f'<span style="color:{PURPLE}">Teacher-Student</span> Curriculum Learning for '
                f'<span style="color:{SECTION_COLORS["3"][0]}">LLM Fine-Tuning</span>', 500, 34, PAGE_WIDTH - 1000,
                100, size=84, color=INDIGO, bold=True, align="center")
    poster.text("Kawther Aarizou, Yanis Chikhar, Aya El Mir, Zayd Zuhri", 500, 142, PAGE_WIDTH - 1000, 50,
                size=42, color=INK, align="center")
    poster.text("IFT6269<br>Probabilistic Graphical Models<br>Fall 2026", PAGE_WIDTH - MARGIN - 460, 58, 460, 110,
                size=29, color=SECONDARY, align="right", valign="middle", count=False)
    poster.add("", f"rounded=0;whiteSpace=wrap;html=1;fillColor={DEEP_PURPLE};gradientColor={PURPLE};"
                   f"gradientDirection=east;strokeColor=none;", 0, 222, PAGE_WIDTH, 104)
    poster.text("We test Teacher-Student Curriculum Learning (TSCL) on LLM fine-tuning. It works for an LSTM "
                "learning addition from scratch, but no TSCL teacher clearly beats ordinary SFT on MATH.",
                MARGIN, 222, PAGE_WIDTH - 2 * MARGIN, 104, size=38, color="#ffffff", align="center",
                valign="middle")


def graphical_model(poster, x, y, width):
    """The TSCL POMDP unrolled over three rounds: actions a, hidden student s, observed scores o, rewards r.
    Returns its height."""
    purple, blue, orange = SECTION_COLORS["1"][0], "#1f6fcf", "#e8622a"
    centers = [x + width * fraction for fraction in (0.08, 0.385, 0.69)]
    node = 88
    shape = {
        "a": f"rounded=0;whiteSpace=wrap;html=1;fillColor=#ffffff;strokeColor={purple};strokeWidth=3;{FONT}fontSize=28;",
        "s": f"ellipse;whiteSpace=wrap;html=1;fillColor=#ffffff;strokeColor={INDIGO};strokeWidth=3;{FONT}fontSize=28;",
        "o": f"ellipse;whiteSpace=wrap;html=1;fillColor=#cfe1f7;strokeColor={blue};strokeWidth=3;{FONT}fontSize=28;",
        "r": f"rhombus;whiteSpace=wrap;html=1;fillColor=#fde3cf;strokeColor={orange};strokeWidth=3;{FONT}fontSize=24;",
    }
    rows = {"a": y + 16, "s": y + 196, "o": y + 376}
    subscripts = ["t", "t+1", "t+2"]
    ids = {}
    for column, (center, subscript) in enumerate(zip(centers, subscripts)):
        for kind in ("a", "s", "o"):
            ids[kind, column] = poster.add(f"\\({kind}_{{{subscript}}}\\)", shape[kind], center - node / 2,
                                           rows[kind], node, node)
    for column in range(2):                      # each reward compares two consecutive observations
        middle = (centers[column] + centers[column + 1]) / 2
        ids["r", column] = poster.add(f"\\(r_{{{subscripts[column + 1]}}}\\)", shape["r"], middle - 40,
                                      rows["o"] + 4, 80, 80)
    for column in range(3):
        poster.edge(ids["s", column], ids["o", column], INDIGO)
    for column in range(2):
        poster.edge(ids["s", column], ids["s", column + 1], INDIGO)
        poster.edge(ids["a", column], ids["s", column + 1], purple)
        poster.edge(ids["o", column], ids["r", column], orange)
        poster.edge(ids["o", column + 1], ids["r", column], orange)
    for kind, label, color in [("a", "teacher's<br>action", purple), ("s", "student<br>(hidden)", INDIGO),
                               ("o", "scores<br>(observed)", blue)]:
        poster.text(label, centers[2] + node / 2 + 16, rows[kind], x + width - centers[2] - node / 2 - 16, node,
                    size=SMALL, color=color, bold=True, valign="middle", count=False)
    return 492


def build(figures):
    poster = Poster()
    header(poster)
    columns = []

    # ------------------------------------------------------------------ 1. TSCL as a POMDP (column 1)
    column = Column(poster, COLUMN_X[0], COLUMN_WIDTHS[0])
    column.section("1", "TSCL as a POMDP")
    column.paragraph("A teacher chooses which tasks the student trains on, so that it learns faster than with a "
                     "fixed or random order (Matiisen et al., 2017).")
    column.space(graphical_model(poster, column.x, column.y, column.width), after=12)
    column.table([
        ("Hidden state", "the student's weights \\(s_t\\)"),
        ("Action", "the next mix of tasks \\(a_t\\)"),
        ("Observation", "noisy validation scores \\(o_t\\)"),
        ("Reward", "score gain \\(r_t = o_t - o_{t-1}\\)"),
    ], key_width=185, size=29)
    column.bullets([
        "Without actions, this is an HMM.",
        "An ideal teacher keeps a belief \\(p(s_t \\mid o_{1:t}, a_{1:t-1})\\) and updates it by filtering, as in "
        "the forward algorithm.",
        "TSCL's teachers do not keep a belief. They use bandit rules on score changes, an approximate solution of "
        "the POMDP. TSCL Online, for each task \\(k\\):",
    ], after=6)
    column.paragraph("\\(Q_{t+1}(k) = \\alpha\\, r_t(k) + (1-\\alpha)\\, Q_t(k)\\)<br>"
                     "\\(a_t(k) \\propto \\exp\\left(|Q_t(k)|/\\tau\\right)\\)", size=36, align="center", after=24)

    def assumptions(inner):
        inner.heading("Hidden assumptions", color=HIGHLIGHT_TEXT, size=CARD_TITLE)
        inner.paragraph("TSCL's rules only work if:", size=30, after=4)
        inner.bullets(["the scores are reliable (low noise),", "training on a task helps mostly that task,",
                       "the student starts from zero."], size=30, after=10, bullet_color=HIGHLIGHT_BAR)
        inner.paragraph("All three hold in the paper (LSTM, addition). <b>Do they still hold when the student is "
                        "an LLM fine-tuned on math?</b>", size=30, after=0)
    column.panel(HIGHLIGHT, assumptions, bar=HIGHLIGHT_BAR, after=0)
    columns.append(column)

    # ------------------------------------------------------------------ 2. Reproduction (column 2)
    column = Column(poster, COLUMN_X[1], COLUMN_WIDTHS[1])
    column.section("2", "Reproduction of TSCL: LSTM addition")
    column.bullets([
        "Task \\(k\\): add two numbers of up to \\(k\\) digits (\\(k\\) = 1 to 9). An LSTM encoder-decoder is "
        "trained from scratch.",
        "One round: 40,960 training problems, then the teacher sees the accuracy on ~455 validation problems "
        "per task.",
    ])
    column.heading("Rounds until the task is solved", after=4)
    column.figure("reproduction_rounds", figures)
    column.heading("Task mix and accuracy per task (seed 0 of the Sampling teacher, on \\(r\\) instead of "
                   "\\(|r|\\))", after=4)
    column.figure("reproduction_distribution", figures, after=8)
    column.paragraph("All TSCL teachers solve the task in 4,900 to 7,700 rounds on average, close to the paper. "
                     "Uniform sampling and the manual curriculum do not solve it in 20,000 rounds. The teacher "
                     "moves from short to long numbers, one length at a time.", after=34)

    # ------------------------------------------------------------------ 3. LLM SFT (columns 2 and 3)
    column.section("3", "TSCL for LLM SFT on MATH")
    column.bullets([
        "Tasks: the 5 MATH difficulty levels.",
        "Every 50 steps (one round), the teacher sees the accuracy on 32 held-out problems per level and sets "
        "the next mix of levels.",
        "Teachers: TSCL Online and Window (ε-greedy or Boltzmann), and TSCL Sampling.",
        "Baseline: ordinary SFT, the same data in random order.",
    ], after=0)
    columns.append(column)

    column = Column(poster, COLUMN_X[2], COLUMN_WIDTHS[2], color=SECTION_COLORS["3"][0])
    # "Setup" sits on the same line as the section titles, and the table's top rule lines up with their rules.
    column.space(60 - text_height("Setup", column.width, CARD_TITLE, bold=True))
    column.heading("Setup", size=CARD_TITLE, after=0)
    column.table([
        ("Model", "Qwen3-0.6B-Base, plain prompt"),
        ("Data", "DART-Math pool: 1.6M correct solutions of the 7,500 MATH training problems, about 210 per "
                 "problem"),
        ("SFT", "3,000 steps × 32 examples, AdamW, cosine schedule. Teachers: "
                "<span style=\"white-space:nowrap\">lr 2e-5</span>, 1 seed. Ablations: "
                "<span style=\"white-space:nowrap\">lr 1e-5</span>, 3 seeds."),
        ("Test", "MATH-500 every 200 steps, and the full MATH test (5,000 problems) after the last step"),
    ], key_width=100)
    column.heading("Test accuracy of every TSCL teacher (1 seed each)", after=4)
    column.figure("teacher_comparison", figures, after=6)
    column.paragraph("All teachers end between 38.9% and 41.4% on the full MATH test, and ordinary SFT at 41.1%.",
                     size=SMALL, color=SECONDARY)
    column.heading("What the teacher chooses and sees (Window, Boltzmann)", after=4)
    column.figure("teacher_view", figures, after=6)
    column.paragraph("The teacher puts about half of the data on level 3 for the first 1,000 steps, then spreads "
                     "it almost evenly. After step 200, the scores rise much less than they fluctuate, so the "
                     "teacher mostly reacts to noise.", size=SMALL, color=SECONDARY)
    column.heading("Algebra only (lr 1e-5, 1 seed each)", after=4)   # the heading has no line break risk
    column.figure("algebra", figures, after=6)
    column.paragraph("Training data and test problems from Algebra only. The curves cross many times. With 124 test "
                     "problems, the standard error is about 4.4 points.", size=SMALL, color=SECONDARY, after=0)
    columns.append(column)

    # ------------------------------------------------------------------ 4. Interpretation and conclusion (column 4)
    color = SECTION_COLORS["4"][0]
    column = Column(poster, COLUMN_X[3], COLUMN_WIDTHS[3])
    column.section("4", "Why TSCL does not help")
    for title, argument in [
        ("4.1  The student does not start from zero",
         "The LSTM learns addition from random weights, but the LLM already knows math. 94% of its MATH-500 gain "
         "comes in the first 200 steps. Fixed mixes of levels end within 0.4 points of each other, except easy "
         "levels only."),
        ("4.2  The original teacher saw more data",
         "Per round, the LSTM teacher saw 40,960 training problems and ~455 validation problems per task. Ours "
         "sees 1,600 examples and 32 problems per level. Acting every 10 to 200 steps or using larger batches "
         "does not change the result."),
        ("4.3  Levels are not separate tasks",
         "In addition, k-digit sums need (k−1)-digit sums first. MATH levels share most skills, so training on "
         "any level helps all levels. Using the 7 subjects as tasks does not help either."),
        ("4.4  Accuracy is a noisy signal",
         "On 32 problems, accuracy changes between rounds with a standard deviation of 6.2 points, while the real "
         "gain is about 0.15 points per round. Adding the validation loss to the score does not help."),
    ]:
        column.heading(title, size=28, color=color, after=2)
        column.paragraph(argument, size=26, after=18)
    column.heading("Full MATH test accuracy of all ablations", size=26, color=color, after=4)
    column.figure("ablation_summary", figures, after=4)
    column.paragraph("Large dots: mean. Small dots: seeds (2 for fixed mixes, 3 otherwise). Dashed line: ordinary "
                     "SFT.", size=SMALL, color=SECONDARY, after=24)

    def conclusion(inner):
        inner.paragraph("<b>Conclusion.</b> TSCL relies on reliable scores, separate tasks and a student that starts "
                        "from zero. These hold for an LSTM learning addition, but not for LLM SFT on MATH. No TSCL "
                        "teacher and no ablation is clearly better than ordinary SFT.", size=27, color="#ffffff",
                        after=0)
    column.panel(DEEP_PURPLE, conclusion, after=12)
    column.paragraph("Matiisen et al. (2017) Teacher-Student Curriculum Learning · Hendrycks et al. (2021) MATH · "
                     "Tong et al. (2024) DART-Math · Qwen Team (2025) Qwen3", size=18, color=SECONDARY, after=0)
    columns.append(column)

    for number, column in enumerate(columns, start=1):
        leftover = column.justify()
        print(f"column {number}: {leftover:+.0f} units left before justifying{'  OVERFLOW' if leftover < 0 else ''}")
    print(f"about {poster.words} words")
    for orphan in dict.fromkeys(ORPHANS):
        print("ORPHAN:", orphan)
    return poster


if __name__ == "__main__":
    figures = poster_figures.all_figures(only=sys.argv[1:] or None)
    if sys.argv[1:]:   # redraw only the named figures, reuse the saved SVGs for the others
        for name, (width, height) in poster_figures.FIGURE_SIZES.items():
            if name not in figures:
                figures[name] = (open(os.path.join(poster_figures.FIGURE_DIR, name + ".svg"), "rb").read(), width,
                                 height)
    poster = build(figures)
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "poster.drawio")
    open(path, "w").write(poster.xml())
    print("wrote", path)
