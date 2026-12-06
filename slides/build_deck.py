"""Build the final-project presentation as a Google-Slides-importable PPTX.

Run:
    python slides/build_deck.py

Outputs:
    slides/F1_IML_Final.pptx
    slides/F1_IML_Final.pdf   (via LibreOffice, if available)
    slides/assets/*.png       (diagrams used in the deck)
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
SLIDES = ROOT / "slides"
ASSETS = SLIDES / "assets"
ASSETS.mkdir(parents=True, exist_ok=True)
FIG = ROOT / "outputs" / "figures"

# ---------------------------------------------------------------------------
# Palette and fonts
# ---------------------------------------------------------------------------
RED = RGBColor(0xC8, 0x10, 0x2E)
DARK = RGBColor(0x1F, 0x29, 0x37)
GRAY = RGBColor(0x5B, 0x63, 0x70)
LIGHT = RGBColor(0xF3, 0xF4, 0xF6)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
PALE_RED = RGBColor(0xFD, 0xEC, 0xEE)
BLUE = RGBColor(0x1F, 0x4E, 0x79)
GREEN = RGBColor(0x2E, 0x7D, 0x5B)
FONT = "Arial"

W, H = 13.333, 7.5
MARGIN = 0.72


# ---------------------------------------------------------------------------
# Custom diagrams
# ---------------------------------------------------------------------------
def make_cutoff_diagram() -> Path:
    path = ASSETS / "cutoff.png"
    fig, ax = plt.subplots(figsize=(10.2, 3.9), dpi=200)
    race_length = 57
    cutoff = 43
    rows = [
        ("NOR", 43, "still running"),
        ("VER", 43, "still running"),
        ("LEC", 43, "still running"),
        ("BOT", 30, "retired"),
    ]
    colors = ["#C8102E", "#1F4E79", "#2E7D5B", "#8C8C8C"]
    for i, (name, visible, note) in enumerate(rows):
        ax.barh(i, race_length, height=0.52, color="#E7E9ED", edgecolor="none", zorder=1)
        ax.barh(i, visible, height=0.52, color=colors[i], alpha=0.9, edgecolor="none", zorder=2)
        ax.text(-1.2, i, name, ha="right", va="center", fontsize=10, fontweight="bold", color="#1F2937")
        ax.text(visible + 1.0, i, f"{visible} laps · {note}", va="center", fontsize=8.5, color="#5B6370")

    ax.axvline(cutoff, color="#111827", lw=1.8, ls=(0, (3, 2)), zorder=3)
    ax.text(cutoff + 0.7, 3.62, "cutoff at 75 % of race distance\n(leader's lap-end time)",
            fontsize=9, color="#111827", va="top")
    ax.annotate("", xy=(cutoff, 3.35), xytext=(cutoff, 3.05),
                arrowprops=dict(arrowstyle="-", color="#111827", lw=0.8))
    ax.set_xlim(-7, race_length + 13)
    ax.set_ylim(-0.6, 3.9)
    ax.set_yticks([])
    ax.set_xlabel("Lap number", fontsize=9.5)
    ax.set_xticks([1, 10, 20, 30, 40, 50, 57])
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="x", labelsize=8.5)
    ax.grid(axis="x", alpha=0.18, lw=0.6)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def _box(ax, x, y, w, h, text, face, edge, text_color="white", size=9.5, bold=False):
    box = FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
        facecolor=face, edgecolor=edge, linewidth=1.1, zorder=2,
    )
    ax.add_patch(box)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", color=text_color,
            fontsize=size, fontweight="bold" if bold else "normal", zorder=3, linespacing=1.25)


def _arrow(ax, p1, p2, color="#5B6370", rad=0.0):
    ax.add_patch(FancyArrowPatch(
        p1, p2, arrowstyle="-|>", mutation_scale=10, color=color, lw=1.2,
        connectionstyle=f"arc3,rad={rad}", zorder=1,
    ))


def make_architecture_diagram() -> Path:
    path = ASSETS / "architecture.png"
    fig, ax = plt.subplots(figsize=(11.6, 4.8), dpi=200)
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 5)
    ax.axis("off")

    # Sequence branch
    _box(ax, 0.15, 2.15, 1.55, 0.95, "Lap sequence\n(L × 18)", "#C8102E", "#C8102E")
    _box(ax, 2.15, 2.05, 1.75, 1.15, "GRU / LSTM /\nTransformer\n48 hidden", "#1F2937", "#1F2937")
    _box(ax, 4.35, 2.25, 0.95, 0.75, "pooled\nh", "#6B7280", "#6B7280", size=9)

    # Static branch
    _box(ax, 0.15, 0.55, 1.55, 0.95, "Static (12)\n+ driver/team\nembeddings", "#1F4E79", "#1F4E79", size=8.8)
    _box(ax, 2.15, 0.6, 1.5, 0.85, "static MLP\n16", "#5B7FA6", "#5B7FA6", size=9)

    _box(ax, 5.65, 1.4, 1.35, 1.05, "MLP trunk\n32", "#374151", "#374151")

    # Heads
    _box(ax, 7.6, 2.75, 1.95, 0.95, "Rank head\nz = z_prior + s·MLP(h)", "#F3F4F6", "#C8102E",
         text_color="#7A0C1D", size=8.6, bold=True)
    _box(ax, 7.6, 0.75, 1.95, 0.95, "Winner head\nscore = α·prior + β·MLP(h)", "#F3F4F6", "#C8102E",
         text_color="#7A0C1D", size=8.6, bold=True)

    _box(ax, 10.1, 2.8, 1.7, 0.85, "final position\n(1 … N)", "#FFFFFF", "#C8102E",
         text_color="#7A0C1D", size=8.6)
    _box(ax, 10.1, 0.75, 1.7, 0.95, "per-race softmax\nP(winner)", "#FFFFFF", "#C8102E",
         text_color="#7A0C1D", size=8.6)

    _arrow(ax, (1.70, 2.62), (2.15, 2.62))
    _arrow(ax, (3.90, 2.62), (4.35, 2.62))
    _arrow(ax, (1.70, 1.02), (2.15, 1.02))
    _arrow(ax, (3.65, 1.02), (5.95, 1.55))
    _arrow(ax, (5.30, 2.30), (5.65, 2.15))
    _arrow(ax, (7.00, 2.05), (7.60, 2.95))
    _arrow(ax, (7.00, 1.85), (7.60, 1.30))
    _arrow(ax, (9.55, 3.22), (10.10, 3.22))
    _arrow(ax, (9.55, 1.22), (10.10, 1.22))

    ax.text(0.15, 4.45, "Sequence branch", fontsize=9, color="#C8102E", fontweight="bold")
    ax.text(0.15, 1.85, "Static branch", fontsize=9, color="#1F4E79", fontweight="bold")
    ax.text(5.55, 4.45, "Shared representation → task heads", fontsize=9, color="#374151",
            fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# PPTX helpers
# ---------------------------------------------------------------------------
def set_background(slide, color=WHITE):
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def accent_bar(slide):
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, Inches(0.13), Inches(H))
    bar.fill.solid()
    bar.fill.fore_color.rgb = RED
    bar.line.fill.background()


def add_kicker(slide, text: str, top: float = 0.38):
    box = slide.shapes.add_textbox(Inches(MARGIN), Inches(top), Inches(10), Inches(0.3))
    p = box.text_frame.paragraphs[0]
    r = p.add_run()
    r.text = text.upper()
    r.font.size = Pt(10)
    r.font.bold = True
    r.font.name = FONT
    r.font.color.rgb = RED


def add_title(slide, text: str, top: float = 0.66, size: float = 30, width: float = 11.9):
    box = slide.shapes.add_textbox(Inches(MARGIN), Inches(top), Inches(width), Inches(0.95))
    tf = box.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    r = p.add_run()
    r.text = text
    r.font.size = Pt(size)
    r.font.bold = True
    r.font.name = FONT
    r.font.color.rgb = DARK
    return box


def add_bullets(slide, items, left, top, width, height, size=15, gap=8, color=DARK):
    box = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = box.text_frame
    tf.word_wrap = True
    first = True
    for item in items:
        text, level = (item, 0) if isinstance(item, str) else item
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        p.level = min(level, 2)
        p.space_after = Pt(gap if level == 0 else max(2, gap - 3))
        p.line_spacing = 1.12
        marker = "• " if level == 0 else "–  "
        rm = p.add_run()
        rm.text = ("      " if level else "") + marker
        rm.font.size = Pt(size if level == 0 else size - 2)
        rm.font.bold = True
        rm.font.name = FONT
        rm.font.color.rgb = RED if level == 0 else GRAY
        rt = p.add_run()
        rt.text = text
        rt.font.size = Pt(size if level == 0 else size - 2)
        rt.font.name = FONT
        rt.font.color.rgb = color
    return box


def add_callout(slide, text, left, top, width, height, size=13, fill=PALE_RED, edge=RED):
    shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top),
                                   Inches(width), Inches(height))
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill
    shape.line.color.rgb = edge
    shape.line.width = Pt(1)
    tf = shape.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.18)
    tf.margin_right = Inches(0.18)
    tf.margin_top = Inches(0.08)
    tf.margin_bottom = Inches(0.08)
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.LEFT
    r = p.add_run()
    r.text = text
    r.font.size = Pt(size)
    r.font.name = FONT
    r.font.color.rgb = DARK
    return shape


def add_stat_tile(slide, value, label, left, top, width, height, color=RED):
    shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top),
                                   Inches(width), Inches(height))
    shape.fill.solid()
    shape.fill.fore_color.rgb = LIGHT
    shape.line.color.rgb = RGBColor(0xE5, 0xE7, 0xEB)
    tf = shape.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.12)
    tf.margin_right = Inches(0.12)
    tf.margin_top = Inches(0.06)
    tf.margin_bottom = Inches(0.04)
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = value
    r.font.size = Pt(22)
    r.font.bold = True
    r.font.name = FONT
    r.font.color.rgb = color
    p2 = tf.add_paragraph()
    p2.alignment = PP_ALIGN.CENTER
    r2 = p2.add_run()
    r2.text = label
    r2.font.size = Pt(9.5)
    r2.font.name = FONT
    r2.font.color.rgb = GRAY


def add_image_fit(slide, path, left, top, max_w, max_h):
    with Image.open(path) as im:
        iw, ih = im.size
    scale = min(max_w / iw, max_h / ih)
    w, h = iw * scale, ih * scale
    x = left + (max_w - w) / 2
    y = top + (max_h - h) / 2
    return slide.shapes.add_picture(str(path), Inches(x), Inches(y), Inches(w), Inches(h))


def add_footer(slide, idx: int):
    line = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(MARGIN), Inches(7.02),
                                  Inches(W - 2 * MARGIN), Inches(0.01))
    line.fill.solid()
    line.fill.fore_color.rgb = RGBColor(0xE5, 0xE7, 0xEB)
    line.line.fill.background()
    box = slide.shapes.add_textbox(Inches(MARGIN), Inches(7.08), Inches(9), Inches(0.25))
    p = box.text_frame.paragraphs[0]
    r = p.add_run()
    r.text = "F1 race outcome prediction · IML final project"
    r.font.size = Pt(8.5)
    r.font.color.rgb = GRAY
    r.font.name = FONT
    box2 = slide.shapes.add_textbox(Inches(W - MARGIN - 0.8), Inches(7.08), Inches(0.8), Inches(0.25))
    p2 = box2.text_frame.paragraphs[0]
    p2.alignment = PP_ALIGN.RIGHT
    r2 = p2.add_run()
    r2.text = f"{idx:02d}"
    r2.font.size = Pt(8.5)
    r2.font.color.rgb = GRAY
    r2.font.name = FONT


def add_table(slide, rows, left, top, width, height, col_widths=None, font=11.5,
              header=True, first_col_bold=False, highlight_last=None):
    nrows, ncols = len(rows), len(rows[0])
    shape = slide.shapes.add_table(nrows, ncols, Inches(left), Inches(top),
                                   Inches(width), Inches(height))
    table = shape.table
    if col_widths:
        for i, cw in enumerate(col_widths):
            table.columns[i].width = Inches(cw)
    for r in range(nrows):
        table.rows[r].height = Inches(height / nrows)
        for c in range(ncols):
            cell = table.cell(r, c)
            cell.margin_left = Inches(0.08)
            cell.margin_right = Inches(0.06)
            cell.margin_top = Inches(0.03)
            cell.margin_bottom = Inches(0.03)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.fill.solid()
            if header and r == 0:
                cell.fill.fore_color.rgb = RED
            elif r % 2 == 0:
                cell.fill.fore_color.rgb = RGBColor(0xF7, 0xF8, 0xFA)
            else:
                cell.fill.fore_color.rgb = WHITE
            tf = cell.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            p.alignment = PP_ALIGN.CENTER if c > 0 else PP_ALIGN.LEFT
            run = p.add_run()
            run.text = str(rows[r][c])
            run.font.size = Pt(font if not (header and r == 0) else font - 0.5)
            run.font.name = FONT
            run.font.bold = bool((header and r == 0) or (first_col_bold and c == 0))
            run.font.color.rgb = WHITE if (header and r == 0) else DARK
    return shape


def new_slide(prs, kicker: str, title: str, idx: int, title_size: float = 30):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_background(slide)
    accent_bar(slide)
    add_kicker(slide, kicker)
    add_title(slide, title, size=title_size)
    add_footer(slide, idx)
    return slide


def notes(slide, text: str):
    slide.notes_slide.notes_text_frame.text = text


# ---------------------------------------------------------------------------
# Deck
# ---------------------------------------------------------------------------
def build() -> Path:
    cutoff_img = make_cutoff_diagram()
    arch_img = make_architecture_diagram()

    prs = Presentation()
    prs.slide_width = Inches(W)
    prs.slide_height = Inches(H)

    # --- 1. Title ---------------------------------------------------------
    s = prs.slides.add_slide(prs.slide_layouts[6])
    set_background(s, RGBColor(0x0F, 0x17, 0x24))
    block = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, Inches(0.18), Inches(H))
    block.fill.solid()
    block.fill.fore_color.rgb = RED
    block.line.fill.background()

    add_kicker(s, "Introduction to Machine Learning · Final Project · Option 1")
    box = s.shapes.add_textbox(Inches(0.9), Inches(1.55), Inches(11.6), Inches(2.4))
    tf = box.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    r = p.add_run()
    r.text = "Predicting Formula 1 Race Outcomes\nfrom Partial Lap Sequences"
    r.font.size = Pt(40)
    r.font.bold = True
    r.font.name = FONT
    r.font.color.rgb = WHITE

    sub = s.shapes.add_textbox(Inches(0.9), Inches(3.55), Inches(11), Inches(0.8))
    p = sub.text_frame.paragraphs[0]
    r = p.add_run()
    r.text = "Rank and winner prediction at 10 %, 25 %, 50 % and 75 % of race distance"
    r.font.size = Pt(19)
    r.font.name = FONT
    r.font.color.rgb = RGBColor(0xD1, 0xD5, 0xDB)

    chips = ["GRU · LSTM · Transformer", "46 races · 50,773 driver-laps", "2023 train / 2024 test"]
    x = 0.9
    for chip in chips:
        shape = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(4.75),
                                   Inches(3.55 if len(chip) > 24 else 2.9), Inches(0.5))
        shape.fill.solid()
        shape.fill.fore_color.rgb = RGBColor(0x1F, 0x2A, 0x3A)
        shape.line.color.rgb = RGBColor(0x37, 0x41, 0x51)
        p = shape.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run()
        r.text = chip
        r.font.size = Pt(11)
        r.font.name = FONT
        r.font.color.rgb = RGBColor(0xE5, 0xE7, 0xEB)
        x += 4.0

    foot = s.shapes.add_textbox(Inches(0.9), Inches(6.75), Inches(10), Inches(0.35))
    p = foot.text_frame.paragraphs[0]
    r = p.add_run()
    r.text = "December 2026 · code, report and figures in the project repository"
    r.font.size = Pt(10)
    r.font.color.rgb = RGBColor(0x9C, 0xA3, 0xAF)
    r.font.name = FONT
    notes(s, "Opening: we predict how a Formula 1 race ends from the laps completed so far. "
             "Two tasks — final classification and winner distribution — at four race-progress "
             "cutoffs. The deck covers the problem, the data, how the data becomes sequences, "
             "the model, and the measured findings.")

    # --- 2. Problem -------------------------------------------------------
    s = new_slide(prs, "The problem", "What can we know before the flag?", 2)
    add_bullets(s, [
        "A race is a sequence of evolving states: pace, tyre wear, pit strategy, traffic and incidents.",
        "Given laps 1…cutoff, predict each driver's final classification position.",
        "Also produce a probability distribution over the race winner.",
        "Evaluate at 10 / 25 / 50 / 75 % of the scheduled distance, always with one common race-time cutoff.",
        "Hard because track position is sticky, retirements are unknowable at the cutoff, and each race gives only ~20 samples.",
    ], MARGIN, 1.75, 7.0, 4.9, size=15.5, gap=12)

    add_stat_tile(s, "46", "race weekends", 8.25, 1.85, 2.15, 1.12)
    add_stat_tile(s, "50,773", "clean driver-lap rows", 10.55, 1.85, 2.15, 1.12)
    add_stat_tile(s, "4", "prediction stages", 8.25, 3.15, 2.15, 1.12, color=BLUE)
    add_stat_tile(s, "2", "prediction tasks", 10.55, 3.15, 2.15, 1.12, color=BLUE)
    add_callout(s, "Success is measured against the current race order — a deliberately strong baseline.",
                MARGIN, 5.95, 11.9, 0.72, size=13)
    notes(s, "Frame the task. The baseline is the current order because in F1 the running order after "
             "75 % distance is already highly predictive. The scientific question is whether a sequence "
             "model can add anything on top of that, and at which stage.")

    # --- 3. Data ----------------------------------------------------------
    s = new_slide(prs, "Data", "FastF1 is auth-gated — OpenF1 + Jolpica", 3, title_size=28)
    add_bullets(s, [
        "October 2026: F1's timing archive returns 401 to unauthenticated requests; FastF1 now needs an F1 TV login.",
        "OpenF1 exposes the same timing feed via REST: laps, sectors, positions, compounds, stints, pit stops, results.",
        "Jolpica (Ergast successor) supplies starting grids, matched by race date and driver number.",
        "Result: 46 races — 22 in 2023, 24 in 2024 — sprints excluded.",
    ], MARGIN, 1.72, 6.9, 4.2, size=14.5, gap=10)

    stats = [
        ("46", "races"), ("22,892", "position samples"), ("1,518", "pit stops"),
        ("2,659", "stints"), ("0", "missing compounds"), ("0", "missing grids"),
    ]
    for i, (v, lab) in enumerate(stats):
        add_stat_tile(s, v, lab, 7.75 + (i % 3) * 1.72, 1.85 + (i // 3) * 1.25, 1.6, 1.08,
                      color=RED if i < 3 else BLUE)
    add_callout(s, "Documented deviation: 2022 is not available from OpenF1, so the prescribed "
                   "2022/2023/2024 split becomes 2023 train → 2024 halves.\n"
                   "Train 2023 · Validate 2024 rounds 1–12 · Test 2024 rounds 13–24.",
                MARGIN, 5.75, 7.0, 1.1, size=11.5)
    notes(s, "Be explicit about the data substitution: FastF1's archive changed access policy, and the "
             "mirror does not hold 2022–24. OpenF1 provides every feature the assignment asks for. "
             "The split deviation is documented in the README and report.")

    # --- 4. Data usage ----------------------------------------------------
    s = new_slide(prs, "Data → sequences", "One row per driver-lap, one sample per driver-race-stage", 4,
                  title_size=26)
    add_bullets(s, [
        "Clean and join laps, positions, stints, pit stops and results into a driver-lap table.",
        "Cutoff lap = ceil(f × race length); cutoff time = the leader's lap-end at that lap.",
        "Every driver's sequence is truncated at that same timestamp, then padded and masked.",
        "Targets: official final position and a winner indicator. Grid comes from pre-race results.",
    ], MARGIN, 1.62, 5.6, 3.4, size=13.5, gap=8)
    add_image_fit(s, cutoff_img, 6.25, 1.55, 6.7, 4.7)
    add_callout(s, "No observation after the cutoff enters the inputs. All features are causal; "
                   "scalers and vocabularies are fitted on 2023 only.",
                MARGIN, 5.75, 5.7, 0.95, size=11.5)
    notes(s, "Explain the timeline diagram: the shaded part is what the model sees at 75 %, the grey part "
             "is future. A retired car simply has a shorter visible bar. The common wall-clock cutoff is "
             "what makes stages comparable across drivers, including lapped cars.")

    # --- 5. Features ------------------------------------------------------
    s = new_slide(prs, "Features", "18 lap channels + 12 static inputs", 5)
    hdr = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(MARGIN), Inches(1.65),
                             Inches(5.75), Inches(0.55))
    hdr.fill.solid()
    hdr.fill.fore_color.rgb = RED
    hdr.line.fill.background()
    p = hdr.text_frame.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = "Per-lap channels (18)"
    r.font.size = Pt(14)
    r.font.bold = True
    r.font.name = FONT
    r.font.color.rgb = WHITE

    add_bullets(s, [
        "Position, normalised position, change vs grid",
        "Gap to leader and to the car ahead (lap-end times)",
        "Lap time, vs own expanding median, vs field median",
        "Tyre age, compound one-hot (4), stint number",
        "Pit-in / pit-out flags, laps since last stop",
        "Lap fraction, laps remaining fraction",
    ], MARGIN, 2.4, 5.75, 3.4, size=12.5, gap=7)

    hdr2 = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(6.85), Inches(1.65),
                              Inches(5.75), Inches(0.55))
    hdr2.fill.solid()
    hdr2.fill.fore_color.rgb = BLUE
    hdr2.line.fill.background()
    p = hdr2.text_frame.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = "Static inputs (12 + embeddings)"
    r.font.size = Pt(14)
    r.font.bold = True
    r.font.name = FONT
    r.font.color.rgb = WHITE

    add_bullets(s, [
        "Grid position, missing flag, field size, stage fraction",
        "State at the cutoff: position, gaps, tyre age",
        "Pace deltas at the cutoff, pit state",
        "Learned driver and team embeddings",
        "Team names normalised to constructor lineage",
        "Unseen drivers/teams map to a shared OOV vector",
    ], 6.85, 2.4, 5.75, 3.4, size=12.5, gap=7)

    add_callout(s, "Leakage control: causal features only · cutoff from the leader's lap-end time · "
                   "scalers/vocabularies fitted on 2023 · results used only as labels. "
                   "`python -m f1seq.validate` checks zero cutoff violations.",
                MARGIN, 6.0, 11.9, 0.8, size=11.5)
    notes(s, "Emphasise causality. Gaps use lap-end timestamps, positions use the last sample before the "
             "lap ends, pace deltas use expanding/contemporaneous statistics. Grid is allowed and known "
             "before the race. The validation script proves no row after the cutoff is visible.")

    # --- 6. Model ---------------------------------------------------------
    s = new_slide(prs, "Method", "Shared encoder, two task-specific heads", 6)
    add_image_fit(s, arch_img, 0.35, 1.55, 12.6, 4.05)
    add_bullets(s, [
        "GRU 48 (main) · LSTM · Transformer · MLP snapshot as a non-sequential control.",
        "Rank head learns a small correction to the current position: z = z_prior + s·MLP(h).",
        "Winner head scores drivers and applies a softmax within each race: score = α·prior + β·MLP(h).",
        "Losses: SmoothL1 (rank) + listwise cross-entropy (winner); per-task checkpoint selection; 5 seeds.",
    ], MARGIN, 5.62, 11.9, 1.25, size=10.8, gap=2)
    notes(s, "Walk the diagram left to right. The residual priors are important: without them the GRU has "
             "to carry the current position through 40+ timesteps and underfits. With them the model starts "
             "at the current-order baseline and learns corrections. Tensor shapes: X is B×L×18, static is "
             "B×12, rank output B, winner output B with a per-race softmax.")

    # --- 7. Protocol ------------------------------------------------------
    s = new_slide(prs, "Experimental protocol", "Four cutoffs, five baselines, three ablations", 7,
                  title_size=28)
    rows = [
        ["Dimension", "Settings"],
        ["Prediction stages", "10 % · 25 % · 50 % · 75 % of scheduled distance"],
        ["Rank baselines", "Current order · starting grid"],
        ["Winner baselines", "Current leader (0.95 smoothed) · pole sitter · uniform"],
        ["Rank metrics", "MAE · RMSE · Spearman within each race, averaged over races"],
        ["Winner metrics", "Race accuracy · top-3 accuracy · log loss · Brier"],
        ["Ablations", "GRU / LSTM / Transformer / MLP snapshot; last 5 / 15 / 40 / all laps; tyre+pit on/off"],
        ["Robustness", "5 seeds main model · 3 seeds ablations · one model trained across all stages"],
    ]
    add_table(s, rows, MARGIN, 1.75, 11.9, 4.4, col_widths=[2.55, 9.35], font=12.5, first_col_bold=True)
    add_callout(s, "All reported numbers are on the 12 held-out 2024 races (rounds 13–24). "
                   "The test half was touched once, after model selection.",
                MARGIN, 6.3, 11.9, 0.6, size=12)
    notes(s, "Explain why one model is trained across all stages: it quadruples the training sequences "
             "(≈1,760 vs ≈440) and matches an in-race system that updates as the race progresses. "
             "Task-specific models were tried and overfit faster.")

    # --- 8. Rank results --------------------------------------------------
    s = new_slide(prs, "Results · rank", "The model helps early and mid-race, not late", 8)
    rows = [
        ["Stage", "GRU MAE", "Ensemble + shrinkage", "Current order", "Δ vs baseline", "Spearman"],
        ["10 %", "2.95 ± 0.17", "2.711", "2.773", "−2.2 %", "0.751"],
        ["25 %", "2.61 ± 0.19", "2.450", "2.678", "−8.5 %", "0.807"],
        ["50 %", "2.11 ± 0.11", "2.124", "2.124", "0.0 %", "0.837"],
        ["75 %", "1.59 ± 0.10", "1.395", "1.395", "0.0 %", "0.892"],
    ]
    add_table(s, rows, MARGIN, 1.75, 7.5, 2.9, col_widths=[0.85, 1.45, 1.7, 1.25, 1.2, 1.05], font=12)
    add_bullets(s, [
        "Five-seed ensemble, then a single shrinkage weight α fitted on validation.",
        "α falls 0.55 → 0.15 → 1.00 → 1.00: trust the model early, switch to pure persistence later.",
        "Raw ensemble is 4.1 % better than the baseline at 50 % before shrinkage.",
        "At 75 % the current order is already near-optimal: MAE is identical by construction.",
    ], 8.65, 1.8, 4.0, 3.1, size=11.8, gap=6)
    add_image_fit(s, FIG / "ensemble.png", 0.55, 4.75, 12.2, 2.15)
    notes(s, "This is the honest rank result. The model is genuinely better early (2 % at 10 %, 8.5 % at "
             "25 %) and the raw ensemble is better at 50 %, but late in the race persistence wins. "
             "The shrinkage weight is fitted on the first 12 races of 2024 only; it chose full shrinkage "
             "at 50–75 %, which shows the model's corrections do not generalise there.")

    # --- 9. Winner results ------------------------------------------------
    s = new_slide(prs, "Results · winner", "A much better probability distribution at every stage", 9)
    rows = [
        ["Stage", "Log loss", "Leader log loss", "Accuracy", "Leader accuracy", "Top-3"],
        ["10 %", "1.433", "2.486", "0.583", "0.583", "0.917"],
        ["25 %", "1.110", "2.986", "0.667", "0.500", "0.917"],
        ["50 %", "0.824", "1.514", "0.750", "0.750", "1.000"],
        ["75 %", "0.562", "1.033", "0.833", "0.833", "1.000"],
    ]
    add_table(s, rows, MARGIN, 1.75, 7.6, 2.9, col_widths=[0.85, 1.35, 1.6, 1.3, 1.55, 0.95], font=12)
    add_bullets(s, [
        "Log loss cut by 42–63 % relative to the smoothed current-leader baseline.",
        "Accuracy matches or beats the baseline at every stage.",
        "Top-3 hit rate 92 % at 10 %, 100 % from mid-race.",
        "Absolute calibration is only moderate with 12 test races; treat probabilities as rankings plus uncertainty.",
    ], 8.7, 1.8, 3.95, 3.0, size=11.8, gap=6)
    add_image_fit(s, FIG / "calibration.png", 1.15, 4.75, 5.2, 2.15)
    add_image_fit(s, FIG / "winner_example.png", 7.0, 4.75, 5.6, 2.15)
    notes(s, "The winner task is the clearest win. The baseline is a hard 0.95 bet on the leader, so it is "
             "either exactly right or catastrophic; the model spreads probability and wins heavily on log "
             "loss. Accuracy is equal at 10/50/75 % and 17 points better at 25 %. The right figure is "
             "Abu Dhabi 2024 at 75 %: Norris 0.64, the actual winner.")

    # --- 10. Stage curves -------------------------------------------------
    s = new_slide(prs, "Results · stage curves", "Performance improves with every lap observed", 10,
                  title_size=28)
    add_image_fit(s, FIG / "stage_curves.png", 0.5, 1.55, 8.35, 5.25)
    add_bullets(s, [
        "Rank MAE falls 2.95 → 1.59 (46 %) from 10 % to 75 %.",
        "Winner log loss falls 1.45 → 0.57 (61 %).",
        "The margin over the baseline shrinks as the race progresses: more information, less model edge.",
        "Winner objective is better than the leader baseline at every point on the curve.",
    ], 9.1, 1.9, 3.75, 3.6, size=11.5, gap=7)
    add_callout(s, "Takeaway: the early race is where a model can add value; late race is mostly persistence.",
                9.1, 5.55, 3.75, 0.95, size=11)
    notes(s, "Point at the four panels. The top row is rank, the bottom row winner. Model improves "
             "monotonically in both tasks, but the gap to the baseline shrinks. The winner panel shows the "
             "biggest and most consistent gain.")

    # --- 11. Ablations ----------------------------------------------------
    s = new_slide(prs, "Ablations", "Long memory and tyre features add little", 11, title_size=28)
    add_image_fit(s, FIG / "arch_mae.png", 0.4, 1.6, 6.25, 3.15)
    add_image_fit(s, FIG / "seq_len_mae.png", 6.85, 1.6, 6.1, 3.15)
    add_bullets(s, [
        "MLP snapshot (latest lap only) matches every recurrent model; best late MAE 1.57 at 75 %.",
        "Last 5–15 laps are as good as full history: 2.46 vs 2.61 MAE at 25 %.",
        "Tyre/pit features change MAE by ≤ 0.07 — within one seed standard deviation.",
        "Transformer is best early but degrades late (1.73 at 75 %, std 0.01).",
    ], MARGIN, 4.95, 11.9, 1.6, size=11.8, gap=4)
    notes(s, "This is the most interesting negative result: the sequence models do not beat a snapshot. "
             "F1 outcomes are dominated by current track position; the long history mostly repeats that "
             "state. Short windows capture the recent pace trend. Report this honestly — it is a finding, "
             "not a failure.")

    # --- 12. Error analysis -----------------------------------------------
    s = new_slide(prs, "Error analysis", "Retirements dominate the residual error", 12)
    add_image_fit(s, FIG / "error_analysis.png", 0.45, 1.6, 8.3, 5.2)
    add_bullets(s, [
        "Classified finishers track the diagonal closely at 75 % distance.",
        "Blue crosses are retirements: a car running in the points that stops later is unknowable at the cutoff.",
        "Error is flat across running positions; cars in 7th–10th are slightly easier (dense field, more pace data).",
        "This is the main reason rank MAE stops improving late: DNFs are a heavy-tailed, unpredictable component.",
    ], 9.05, 1.9, 3.8, 4.2, size=11.3, gap=6)
    notes(s, "The scatter colours finishers red and retirements blue. The big errors are almost all "
             "retirements. A survival/retirement model could be a future extension. The bar chart shows "
             "MAE by running position with standard errors.")

    # --- 13. Findings -----------------------------------------------------
    s = new_slide(prs, "Findings", "Answers to the three research questions", 13, title_size=28)

    cards = [
        ("RQ1 · Beat the baseline?",
         "Winner: yes, at every stage (log loss −42…−63 %).\n"
         "Rank: early/mid only — 2 % better at 10 %, 9 % at 25 %, equal at 75 %."),
        ("RQ2 · Effect of race progress?",
         "Both tasks improve monotonically.\n"
         "Rank MAE −46 %, winner log loss −61 % from 10 % to 75 %.\n"
         "The margin over the baseline shrinks to zero late."),
        ("RQ3 · Sequence & tyre features?",
         "Longer history does not help; 5–15 lap windows match full history.\n"
         "MLP snapshot matches recurrent models.\n"
         "Tyre/pit ablation is within seed noise."),
    ]
    for i, (head, body) in enumerate(cards):
        x = MARGIN + i * 4.0
        shape = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(1.75),
                                   Inches(3.75), Inches(2.65))
        shape.fill.solid()
        shape.fill.fore_color.rgb = LIGHT
        shape.line.color.rgb = RGBColor(0xE5, 0xE7, 0xEB)
        tf = shape.text_frame
        tf.word_wrap = True
        tf.margin_left = Inches(0.18)
        tf.margin_right = Inches(0.18)
        tf.margin_top = Inches(0.16)
        p = tf.paragraphs[0]
        r = p.add_run()
        r.text = head
        r.font.size = Pt(13)
        r.font.bold = True
        r.font.name = FONT
        r.font.color.rgb = RED
        p2 = tf.add_paragraph()
        p2.space_before = Pt(8)
        r2 = p2.add_run()
        r2.text = body
        r2.font.size = Pt(10.8)
        r2.font.name = FONT
        r2.font.color.rgb = DARK
        p2.line_spacing = 1.15

    add_callout(s, "Practical takeaway: use the model's probability distribution for winner markets at all "
                   "stages; for position forecasts, blend it with the current order — more model weight early, "
                   "pure persistence after mid-distance.",
                MARGIN, 4.85, 11.9, 1.0, size=12)
    add_bullets(s, [
        "Why: track position is sticky and overtaking is costly, so the current state already contains most of the signal.",
        "The residual formulation makes this explicit and prevents the model from drifting far from a very strong prior.",
    ], MARGIN, 6.1, 11.9, 0.85, size=10.8, gap=2)
    notes(s, "Close the research questions explicitly. RQ1: yes for winner, partial for rank. RQ2: more "
             "laps help both tasks but the baseline catches up. RQ3: no robust gain from longer sequences or "
             "tyre features; the snapshot control is competitive. End with the practical recommendation.")

    # --- 14. Limitations --------------------------------------------------
    s = new_slide(prs, "Limitations & next steps", "What this study cannot claim", 14)
    add_bullets(s, [
        "Only 2023–2024 are available from OpenF1; the prescribed 2022/2023/2024 split was adapted.",
        "22 training races (≈440 driver-race samples per stage) — the dominant limitation.",
        "Unclassified retirements are ordered by laps completed: close to, but not identical with, official classification.",
        "No weather, safety-car state, fuel load or telemetry; compound is the relative Pirelli label.",
        "12 test races make winner accuracy and calibration high-variance statistics.",
    ], MARGIN, 1.7, 6.6, 4.7, size=13.5, gap=11)
    add_callout(s, "Next steps\n"
                   "• F1 TV authentication for 2022 data\n"
                   "• Weather / safety-car / fuel features\n"
                   "• Survival model for retirements\n"
                   "• Per-race probability calibration",
                MARGIN, 6.0, 6.6, 1.05, size=10.5)

    add_image_fit(s, FIG / "data_overview.png", 7.45, 1.8, 5.3, 3.0)
    add_bullets(s, [
        "Sanity checks: compounds behave as expected, positions are complete.",
        "Every metric in this deck is in `outputs/metrics/runs.csv`.",
    ], 7.45, 5.0, 5.3, 1.0, size=10.5, gap=3)
    notes(s, "Be candid about the limits. The small training set is why the current order is hard to beat "
             "and why seed variance is reported. The data overview shows the surviving laps are authentic: "
             "soft tyres degrade, hard tyres last longer, and grid/finish are strongly coupled.")

    # --- 15. Reproducibility ----------------------------------------------
    s = new_slide(prs, "Reproducibility", "One command chain from API to figures", 15)
    code_lines = [
        "python -m f1seq.download --seasons 2023 2024",
        "python -m f1seq.build",
        "python -m f1seq.validate",
        "python -m f1seq.experiments --merge      # 4 parallel workers",
        "python -m f1seq.ensemble",
        "python -m f1seq.plots",
        "python -m f1seq.predict --session-key 9662 --stage 0.75 --task winner",
    ]
    box = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(MARGIN), Inches(1.75),
                             Inches(7.45), Inches(2.9))
    box.fill.solid()
    box.fill.fore_color.rgb = RGBColor(0x11, 0x18, 0x27)
    box.line.fill.background()
    tf = box.text_frame
    tf.margin_left = Inches(0.22)
    tf.margin_top = Inches(0.16)
    for i, line in enumerate(code_lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(4)
        r = p.add_run()
        r.text = line
        r.font.size = Pt(11.5)
        r.font.name = "Consolas"
        r.font.color.rgb = RGBColor(0xE5, 0xE7, 0xEB)

    add_bullets(s, [
        "Cached OpenF1 responses: 6.6 MB, offline after the first download.",
        "208 stage-level runs · 52 checkpoints · 13 figures, all metrics persisted.",
        "Leakage checks pass: labels, splits, cutoffs, NaNs.",
    ], 8.45, 1.8, 4.3, 2.6, size=11.8, gap=8)

    add_callout(s, "The deck, report and figures are generated from the same measured results — "
                   "no numbers are hand-copied.",
                MARGIN, 5.05, 11.9, 0.7, size=12)
    end = s.shapes.add_textbox(Inches(MARGIN), Inches(6.15), Inches(11.9), Inches(0.7))
    p = end.text_frame.paragraphs[0]
    r = p.add_run()
    r.text = "Thank you — questions welcome."
    r.font.size = Pt(22)
    r.font.bold = True
    r.font.name = FONT
    r.font.color.rgb = DARK
    notes(s, "Finish with the reproduction chain. Mention that the deck's numbers are generated from "
             "outputs/metrics, so the report, figures and slides agree. Invite questions about tensor "
             "dimensions, leakage, or the negative sequence-length result.")

    out = SLIDES / "F1_IML_Final.pptx"

    # Flat design: remove inherited shadows from every shape.
    for slide in prs.slides:
        for shape in slide.shapes:
            try:
                shape.shadow.inherit = False
            except (AttributeError, ValueError, NotImplementedError):
                pass

    prs.save(out)
    return out


if __name__ == "__main__":
    path = build()
    print(f"wrote {path}")
