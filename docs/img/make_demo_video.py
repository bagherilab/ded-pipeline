"""Render the README's walkthrough video (docs/img/ded_demo.mp4 and a GIF preview).

    python docs/img/make_demo_video.py RUN_DIR SCREENS_DIR DEMO_JSON OUT_DIR [--preview]

RUN_DIR is a finished run directory copied back from the cluster: the files the GUI
exported (run_spec.json, template.xml, the JAR, run.sh, env.sh, slurm_run.sh, ...),
arcade_outputs/ with every generation's tables and the final files, slurm_logs/ with the
logs of slurm_run.sh's jobs, dry_run.txt (the output of `bash run.sh --dry-run`) and listing.tsv, the
cluster's listing of the folders the video opens (the ARCADE outputs are too large to
copy back), one line per entry:

    f|d <TAB> size in bytes <TAB> YYYY-MM-DD HH:MM <TAB> path in the run directory
    D <TAB> total size in bytes <TAB> folder        (folder sizes, from du -sb)

The video shows these files' real contents. SCREENS_DIR holds gui_screen1.png,
gui_screen2.png and gui_screen3.png (make_gui_screenshots.py; render them with
QT_SCALE_FACTOR=2 so the enlarged parts stay sharp). DEMO_JSON names the true parameter
values the targets were simulated from, the two parameters to plot, and text replacements
applied to every file shown (to put placeholders in place of account names and paths):

    {"truth": {"SYNTHESIS_DURATION_MU": 637, ...},
     "xy": ["SYNTHESIS_DURATION_MU", "MIGRATORY_THRESHOLD_MU"],
     "replace": [["/gscratch/mylab/me", "/gscratch/<group>/<user>"], ...]}

--preview writes two PNG frames per scene to OUT_DIR instead of the video.
Needs matplotlib, pandas, Pillow and an ffmpeg executable (on PATH, or from the
imageio-ffmpeg package).
"""

from __future__ import annotations

import datetime as dt
import json
import re
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Polygon, Rectangle  # noqa: E402
from PIL import Image  # noqa: E402

FPS = 24
FIG_W, FIG_H, DPI = 12.8, 7.2, 150  # 1920 x 1080
W, H = int(FIG_W * DPI), int(FIG_H * DPI)
# University of Washington colors
PURPLE, DEEP, GOLD, GOLD_DARK = "#4B2E83", "#32006E", "#B7A57A", "#85754D"
LAVENDER, HILITE = "#f1edf7", "#f3ecd9"
INK, MUTED, GRID = "#1f1a2b", "#6b6578", "#d9d4e3"
MONO = "DejaVu Sans Mono"
TOP, BOTTOM = 0.915, 0.075  # content lies between the header and the caption bar
GUI_WIDTH = 980  # logical width of the GUI screenshots; marks use logical pixels

TYPES = {
    ".txt": "Text File",
    ".jar": "JAR File",
    ".sh": "Shell Script",
    ".json": "JSON File",
    ".xml": "XML File",
    ".csv": "CSV File",
    ".png": "PNG File",
    ".out": "Log File",
    ".log": "Log File",
}
ABOUT = {  # the "What it is" column; keys are names or regular expressions
    "README.txt": "the steps to run, in plain text",
    "arcade-logging-necrotic.jar": "the ARCADE model (a copy)",
    "env.sh": "loads Java and Python on the cluster",
    "run.sh": "DED: runs every generation",
    "run_spec.json": "every setting from the GUI",
    "slurm_array.sh": "one node's share of a generation",
    "slurm_run.sh": "every generation, several nodes at a time",
    "slurm_logs": "Slurm writes the job's log here",
    "template.xml": "your ARCADE template",
    "arcade_inputs": "ARCADE input XML of every particle",
    "arcade_outputs": "ARCADE outputs, tables, results",
    "final_candidates.csv": "RESULT: the parameter sets to use",
    "final_particles.csv": "RESULT: last generation, weighted",
    "final_summary.png": "RESULT: histograms",
    r"iter_\d+": "one generation",
    "param_columns.json": "parameter column names",
    "run_spec_used.json": "the settings this run used",
    "run_status.txt": "running, finished or failed",
    "simulation_run.log": "ARCADE errors (empty: none)",
    "targets.json": "the target values",
    "all_param_df.csv": "parameter values of each particle",
    "final_metrics.csv": "metrics of each particle",
    "weights.csv": "random-forest weight of each particle",
    "ess.json": "effective sample size",
    "inputs": "ARCADE output, one folder per particle",
    r"input_\d+": "one particle's simulations",
    "combined_grid.json": "ARCADE settings",
    r".*\.CELLS\.json": "cells at one tick",
    r".*\.LOCATIONS\.json": "their positions",
    "slurm_one_node.sh": "or: every generation on one node",
    r"ded_step_\d+\.out": "one step's log (prepare, analyse)",
    r"ded_node_\d+_\d+\.out": "one node's simulations",
}


def ffmpeg_exe() -> str:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    import imageio_ffmpeg

    return imageio_ffmpeg.get_ffmpeg_exe()


def natural(name: str) -> list:
    return [int(x) if x.isdigit() else x.lower() for x in re.split(r"(\d+)", name)]


# ------------------------------------------------------------------------------ data
class Run:
    def __init__(self, run_dir: Path, demo: dict):
        self.dir = run_dir
        self.replace = demo.get("replace", [])
        out = run_dir / "arcade_outputs"
        self.spec = json.loads((run_dir / "run_spec.json").read_text())
        self.targets = json.loads((out / "targets.json").read_text())
        self.params = [p["label"] for p in self.spec["parameters"]]
        self.ranges = {p["label"]: (p["min"], p["max"]) for p in self.spec["parameters"]}
        self.truth = demo["truth"]
        self.xy = demo["xy"]
        self.candidates = pd.read_csv(out / "final_candidates.csv")
        self.gens = []
        g = 0
        while (out / f"iter_{g}" / "final_metrics.csv").is_file():
            d = out / f"iter_{g}"
            par = pd.read_csv(d / "all_param_df.csv")
            met = pd.read_csv(d / "final_metrics.csv")
            df = par.merge(met, on="input_folder")
            wfile = d / "weights.csv"
            if wfile.is_file():
                wt = pd.read_csv(wfile)
                wt["input_folder"] = "input_" + wt["input_index"].astype(str)
                df = df.merge(wt[["input_folder", "weight"]], on="input_folder", how="left")
            else:
                df["weight"] = 1.0 / len(df)
            self.gens.append(df)
            g += 1
        hp = self.spec["hyperparameters"]
        self.n_particles, self.n_generations = hp["n_particles"], hp["n_generations"]
        self.seeds = self.spec["simulation"]["seeds"]
        # slurm_run.sh chains step jobs: the first prepares generation 0, the last
        # writes the results; each logs the generations it analysed.
        steps = sorted(
            (run_dir / "slurm_logs").glob("ded_step_*.out"), key=lambda p: natural(p.name)
        )
        self.first_log, self.log = steps[0], steps[-1]
        stamp = r"(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d),\d+ - INFO - "
        times, self.ess = [], {}
        for f in steps:
            for ln in f.read_text(errors="replace").splitlines():
                m = re.match(stamp + r"(.*)", ln)
                if not m:
                    continue
                t = dt.datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S")
                times.append(t)
                g = re.match(r"Generation (iter_\d+):", m.group(2))
                if g and g.group(1) not in self.ess:  # when it was first analysed
                    self.ess[g.group(1)] = f"{t:%H:%M}  {m.group(2)}"
        self.minutes = round((max(times) - min(times)).total_seconds() / 60)
        self.entries: dict[str, list] = {}  # folder -> [(name, is_dir, size, mtime)]
        self.du: dict[str, int] = {}
        for line in (run_dir / "listing.tsv").read_text().splitlines():
            kind, size, *rest = line.split("\t")
            if kind == "D":
                self.du[rest[0].removeprefix("./")] = int(size)
                continue
            mtime, path = rest
            parent, _, name = path.removeprefix("./").rpartition("/")
            stamp = dt.datetime.strptime(mtime, "%Y-%m-%d %H:%M")
            self.entries.setdefault(parent, []).append((name, kind == "d", int(size), stamp))

    def text(self, rel: str) -> list[str]:
        """A file's lines with the DEMO_JSON replacements applied."""
        s = (self.dir / rel).read_text(errors="replace")
        for old, new in self.replace:
            s = s.replace(old, new)
        return s.splitlines()

    def listing(self, folder: str) -> list:
        """Folders first, then files, each in natural name order, as a file manager."""
        return sorted(self.entries[folder], key=lambda r: (not r[1], natural(r[0])))


# ------------------------------------------------------------------------------ drawing
def new_fig():
    fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=DPI)
    fig.patch.set_facecolor("white")
    return fig


def to_rgb(fig) -> np.ndarray:
    fig.canvas.draw()
    arr = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    plt.close(fig)
    return arr


def rect(fig, x, y, w, h, **kw):
    fig.add_artist(Rectangle((x, y), w, h, transform=fig.transFigure, **kw))


def bars(fig, caption: str, alpha: float = 1.0):
    rect(fig, 0, TOP, 1, 1 - TOP, color=PURPLE)
    rect(fig, 0, 0, 1, BOTTOM, color=PURPLE)
    fig.text(
        0.5, BOTTOM / 2, caption, ha="center", va="center", fontsize=15, color="white", alpha=alpha
    )


def frame(fig, steps: tuple[int, int], title: str, where: str, caption: str, alpha: float = 1.0):
    """Purple header (where, which steps, title, nine-step strip) and purple caption bar."""
    bars(fig, caption, alpha)
    mid = (1 + TOP) / 2
    place = "CLUSTER" if where == "cluster" else "YOUR COMPUTER"
    step = f"Step {steps[0]}" if steps[0] == steps[1] else f"Steps {steps[0]}–{steps[1]}"
    fig.text(
        0.012,
        mid,
        place,
        color=DEEP,
        fontsize=12,
        fontweight="bold",
        va="center",
        bbox=dict(boxstyle="round,pad=0.35", fc=GOLD if where == "cluster" else "white", ec="none"),
    )
    fig.text(0.16, mid, step, color="white", fontsize=16, fontweight="bold", va="center")
    fig.text(0.28, mid, title, color="white", fontsize=16, va="center")
    for i in range(9):
        on = steps[0] <= i + 1 <= steps[1]
        x = 0.722 + i * 0.0305
        rect(
            fig,
            x,
            TOP + 0.022,
            0.027,
            0.041,
            color=GOLD if on else "white",
            alpha=1 if on else 0.25,
        )
        fig.text(
            x + 0.0135,
            TOP + 0.0425,
            str(i + 1),
            ha="center",
            va="center",
            fontsize=11,
            color=DEEP if on else "white",
            fontweight="bold",
        )


def fade(n_frames: int, i: int, edge: int = 6) -> float:
    return min(1.0, (i + 1) / edge, (n_frames - i) / edge)


def ramp(i: float, start: float, length: float = 6) -> float:
    return float(np.clip((i - start) / length, 0, 1))


FULL = (0.02, BOTTOM + 0.015, 0.96, TOP - BOTTOM - 0.03)


def file_panel(
    fig,
    box: tuple,
    title: str,
    lines: list[str],
    fontsize: float = 11,
    highlight: tuple = (),
    shown: int | None = None,
    dark: bool = False,
):
    """A file viewer: a tab with the file's name, then its lines (a line too long for
    the panel ends in ``…``); ``highlight`` lines are marked in gold."""
    x, y, w, h = box
    width = int((w - 0.014) * FIG_W * 72 / (0.63 * fontsize))
    bg, fg = ("#1d1530", "#ece8f4") if dark else ("#fbfafd", INK)
    fig.add_artist(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            transform=fig.transFigure,
            boxstyle="round,pad=0,rounding_size=0.006",
            fc=bg,
            ec=PURPLE,
            lw=1.5,
        )
    )
    rect(fig, x, y + h - 0.05, w, 0.05, color=PURPLE)
    fig.text(
        x + 0.01,
        y + h - 0.025,
        title,
        color="white",
        fontsize=13,
        family=MONO,
        va="center",
        fontweight="bold",
    )
    step = fontsize * 1.45 / (FIG_H * 72)
    top = y + h - 0.05 - step * 0.9
    n_fit = int((h - 0.055) / step)
    upto = lines if shown is None else lines[:shown]
    visible = upto[-n_fit:] if dark else upto[:n_fit]  # a terminal scrolls
    offset = len(upto) - len(visible) if dark else 0
    for k, line in enumerate(visible):
        text = line if len(line) <= width else line[: width - 1] + "…"
        hl = k + offset in highlight
        fig.text(
            x + 0.01,
            top - k * step,
            text.replace("$", r"\$"),
            fontsize=fontsize,
            family=MONO,
            va="center",
            color=(GOLD if dark else DEEP) if hl else fg,
            fontweight="bold" if hl else "normal",
            bbox=dict(fc=HILITE, ec="none", pad=0.6) if hl and not dark else None,
        )


def icon(fig, x: float, y: float, folder: bool):
    """A small folder (gold) or document (outlined) icon centred on (x, y)."""
    if folder:
        pts = [(-9, -11), (-9, 12), (-3, 12), (-1, 8), (9, 8), (9, -11)]
        fc, ec = GOLD, GOLD_DARK
    else:
        pts = [(-6, -13), (-6, 13), (3, 13), (6, 7), (6, -13)]
        fc, ec = "white", PURPLE
    xy = [(x + dx / 1000, y + dy / 1000) for dx, dy in pts]
    fig.add_artist(Polygon(xy, closed=True, transform=fig.transFigure, fc=fc, ec=ec, lw=1.2))


def about(name: str) -> str:
    if name in ABOUT:
        return ABOUT[name]
    for pattern, text in ABOUT.items():
        if re.fullmatch(pattern, name):
            return text
    return ""


def size_label(n: int) -> str:
    """Sizes as a file manager shows them."""
    if n >= 1024**2:
        return f"{n / 1024**2:,.1f} MB"
    return f"{-(-n // 1024):,} KB"


def explorer(
    fig,
    run: Run,
    folder: str,
    path_label: str,
    rows: list,
    hl: set = frozenset(),
    shown: int | None = None,
    name_w: float = 0.25,
    more: str = "",
    folder_sizes: bool = True,
):
    """A file-manager window: address bar, then Name, Date modified, Type, Size and
    What it is columns for ``rows``; ``hl`` names are highlighted."""
    x0, x1, top = 0.02, 0.98, TOP - 0.02
    fig.add_artist(
        FancyBboxPatch(
            (x0, BOTTOM + 0.02),
            x1 - x0,
            top - BOTTOM - 0.02,
            transform=fig.transFigure,
            boxstyle="round,pad=0,rounding_size=0.006",
            fc="white",
            ec=PURPLE,
            lw=1.5,
        )
    )
    rect(fig, x0, top - 0.065, x1 - x0, 0.065, color=LAVENDER)
    icon(fig, x0 + 0.022, top - 0.0325, True)
    fig.text(
        x0 + 0.04,
        top - 0.0325,
        "  ›  ".join(path_label.split("/")),
        fontsize=16,
        va="center",
        color=DEEP,
        fontweight="bold",
    )
    name_x = x0 + 0.045
    date_x, type_x = name_x + name_w, name_x + name_w + 0.16
    size_r = type_x + 0.165
    about_x = size_r + 0.025
    yh = top - 0.105
    for x, head in ((name_x, "Name"), (date_x, "Date modified"), (type_x, "Type")):
        fig.text(x, yh, head, fontsize=13.5, color=MUTED, va="center")
    fig.text(size_r, yh, "Size", fontsize=13.5, color=MUTED, va="center", ha="right")
    fig.text(about_x, yh, "What it is", fontsize=13.5, color=MUTED, va="center", style="italic")
    rect(fig, x0 + 0.01, yh - 0.025, x1 - x0 - 0.02, 0.0015, color=GRID)
    rh = 0.058
    rows = rows if shown is None else rows[:shown]
    for k, (name, is_dir, size, stamp) in enumerate(rows):
        y = yh - 0.06 - k * rh
        on = name in hl
        if on:
            rect(fig, x0 + 0.01, y - rh / 2, x1 - x0 - 0.02, rh, color=HILITE)
        icon(fig, name_x - 0.018, y, is_dir)
        weight = "bold" if on else "normal"
        fig.text(name_x, y, name, fontsize=15, va="center", color=INK, fontweight=weight)
        hour = stamp.strftime("%I:%M %p").lstrip("0")
        when = f"{stamp.month}/{stamp.day}/{stamp.year} {hour}"
        fig.text(date_x, y, when, fontsize=14, va="center", color=MUTED)
        kind = "File folder" if is_dir else TYPES.get(Path(name).suffix, "File")
        fig.text(type_x, y, kind, fontsize=14, va="center", color=MUTED)
        rel = f"{folder}/{name}".strip("/")
        if is_dir:
            sz = size_label(run.du[rel]) if folder_sizes and rel in run.du else ""
        else:
            sz = size_label(size)
        fig.text(size_r, y, sz, fontsize=14, va="center", color=MUTED, ha="right")
        fig.text(
            about_x, y, about(name), fontsize=14, va="center", color=DEEP if on else INK,
            fontweight=weight,
        )  # fmt: skip
    if more:
        fig.text(name_x, yh - 0.06 - len(rows) * rh, more, fontsize=14, va="center", color=MUTED)


def fmt(v: float) -> str:
    """3 significant digits, whole numbers from 100 on; no thousands separator."""
    return f"{v:.3g}" if abs(v) < 100 else f"{v:.0f}"


# ------------------------------------------------------------------------------ scenes
def scene_intro(run: Run, n: int):
    targets = ", ".join(f"{m} {fmt(v)}" for m, v in run.targets.items())
    cols = [
        (
            "INPUT  (you provide)",
            [
                ("template.xml", "the ARCADE model setup"),
                ("arcade-logging-necrotic.jar", "the ARCADE model"),
                ("parameters to calibrate", f"{len(run.params)}, each with a range"),
                ("target metrics", targets),
            ],
        ),
        (
            "OUTPUT  (DED returns)",
            [
                ("final_candidates.csv", "parameter sets that fit"),
                ("final_particles.csv", "the last generation"),
                ("final_summary.png", "histograms"),
            ],
        ),
    ]
    places = [
        ("Steps 1–4 · your computer", "GUI writes a run folder"),
        ("Steps 5–8 · Slurm cluster", "simulations, every generation"),
        ("Step 9 · your computer", "choose a parameter set"),
    ]
    for i in range(n):
        fig = new_fig()
        bars(
            fig,
            "Worked example: target metrics simulated from known generating parameters, so the "
            "result can be checked",
        )
        fig.text(
            0.5,
            (1 + TOP) / 2,
            "DED pipeline: calibrate an ARCADE model",
            ha="center",
            va="center",
            color="white",
            fontsize=19,
            fontweight="bold",
        )
        fig.text(
            0.5,
            0.82,
            "Goal: find parameter values whose simulations match target metrics",
            ha="center",
            fontsize=19,
            color=INK,
        )
        for k, (head, items) in enumerate(cols):
            a = ramp(i, 4 + 16 * k)
            x = 0.035 + k * 0.5
            fig.add_artist(
                FancyBboxPatch(
                    (x, 0.30),
                    0.43,
                    0.455,
                    transform=fig.transFigure,
                    boxstyle="round,pad=0,rounding_size=0.012",
                    fc=LAVENDER,
                    ec=PURPLE,
                    lw=1.5,
                    alpha=a,
                )
            )
            fig.text(x + 0.02, 0.70, head, fontsize=18, fontweight="bold", color=PURPLE, alpha=a)
            for j, (name, what) in enumerate(items):
                y = 0.635 - j * 0.085
                mono = name.endswith((".xml", ".jar", ".csv", ".png"))
                fig.text(
                    x + 0.02,
                    y,
                    name,
                    fontsize=15,
                    color=DEEP,
                    alpha=a,
                    family=MONO if mono else None,
                    fontweight="bold",
                )
                fig.text(x + 0.02, y - 0.04, what, fontsize=14, color=MUTED, alpha=a)
        fig.text(
            0.5,
            0.53,
            "→",
            ha="center",
            va="center",
            fontsize=40,
            color=GOLD_DARK,
            alpha=ramp(i, 16),
        )
        a = ramp(i, 40)
        for k, (head, what) in enumerate(places):
            x = 0.035 + k * 0.33
            fig.text(x, 0.215, head, fontsize=16, fontweight="bold", color=PURPLE, alpha=a)
            fig.text(x, 0.16, what, fontsize=15, color=MUTED, alpha=a)
        yield to_rgb(fig)


def scene_template(run: Run, n: int):
    lines = run.text("template.xml")
    start = next(k for k, ln in enumerate(lines) if "<population " in ln)
    end = next(k for k, ln in enumerate(lines) if "</population>" in ln)
    part = textwrap.dedent("\n".join(lines[start : end + 1])).splitlines()
    keys = [p.removesuffix("_MU") for p in run.params]
    hl = tuple(k for k, ln in enumerate(part) if any(f'{key}"' in ln for key in keys))
    title = f"template.xml   (lines {start + 1}–{end + 1} of {len(lines)})"
    for i in range(n):
        fig = new_fig()
        frame(
            fig,
            (2, 2),
            "Input: the ARCADE template",
            "local",
            f"Gold: the {len(run.params)} parameters to calibrate; their values here are the "
            "known generating parameters to recover",
            fade(n, i, 8),
        )
        file_panel(fig, FULL, title, part, 10.5, hl)
        yield to_rgb(fig)


MARK_STYLE = {  # kind: (tag, box colour, line style)
    "required": ("REQUIRED", PURPLE, "-"),
    "optional": ("OPTIONAL: keep the default", GOLD_DARK, "--"),
    "action": ("THEN", GOLD, "-"),
}


def scene_screen(img, steps, title, marks, n, caption):
    """The whole GUI screen, with numbered boxes added one by one; the notes beside it
    say what each box is and whether it must be filled in. A mark is
    (kind, note, regions in logical pixels), kind being a MARK_STYLE key."""
    h, w = img.shape[:2]
    s = w / GUI_WIDTH
    ah = TOP - BOTTOM - 0.024
    aw = ah * FIG_H / FIG_W * w / h
    px = 0.012 + aw + 0.018  # the notes' column
    per = n / (len(marks) + 0.6)
    for i in range(n):
        shown = min(len(marks), 1 + int(i / per))
        fig = new_fig()
        frame(fig, steps, title, "local", caption, fade(n, i, 8))
        ax = fig.add_axes((0.012, BOTTOM + 0.012, aw, ah))
        ax.imshow(img, interpolation="lanczos")
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color(GRID)
        y = TOP - 0.05
        for k, (kind, note, regions) in enumerate(marks[:shown]):
            tag, colour, style = MARK_STYLE[kind]
            a = ramp(i, k * per, 5)
            current = k == shown - 1
            for x0, y0, x1, y1 in regions:
                ax.add_patch(
                    Rectangle(
                        (x0 * s, y0 * s), (x1 - x0) * s, (y1 - y0) * s, fill=False, ec=colour,
                        lw=3.5, ls=style, alpha=a,
                    )
                )  # fmt: skip
            bx, by = regions[0][0] * s, regions[0][1] * s
            ax.text(bx, by, str(k + 1), fontsize=12, color="white", fontweight="bold",
                    ha="center", va="center", alpha=a,
                    bbox=dict(boxstyle="circle,pad=0.25", fc=colour, ec="none", alpha=a))  # fmt: skip
            dim = 1.0 if current else 0.55
            fig.text(px + 0.016, y, str(k + 1), fontsize=13, color="white", fontweight="bold",
                     ha="center", va="center", alpha=a * dim,
                     bbox=dict(boxstyle="circle,pad=0.3", fc=colour, ec="none", alpha=a * dim))  # fmt: skip
            fig.text(px + 0.04, y, tag, fontsize=12.5, color=colour, fontweight="bold",
                     va="center", alpha=a * dim)  # fmt: skip
            lines = textwrap.wrap(note, 23)
            for j, line in enumerate(lines):
                fig.text(px + 0.04, y - 0.045 - j * 0.04, line, fontsize=16, color=INK,
                         va="center", alpha=a * dim)  # fmt: skip
            y -= 0.045 + 0.04 * len(lines) + 0.045
        yield to_rgb(fig)


def scene_export_dir(run: Run, n: int):
    # as exported: slurm_logs/ is still empty, made with the other files
    exported = {r[0]: r for r in run.listing("")}["run_spec.json"][3]
    rows = [
        (name, is_dir, size, exported if name == "slurm_logs" else stamp)
        for name, is_dir, size, stamp in run.listing("")
        if name not in ("arcade_inputs", "arcade_outputs")
    ]
    for i in range(n):
        fig = new_fig()
        frame(
            fig,
            (4, 4),
            "Export: the run folder (copy all of it)",
            "local",
            "Copy this whole folder to the cluster: run.sh uses every file in it",
            fade(n, i, 8),
        )
        explorer(
            fig, run, "", "my_calibration", rows, set(), shown=1 + int(i / 3), folder_sizes=False
        )
        yield to_rgb(fig)


def json_block(lines: list[str], key: str) -> tuple[int, int]:
    start = next(k for k, ln in enumerate(lines) if ln.startswith(f'  "{key}"'))
    end = next(k for k in range(start + 1, len(lines)) if re.match(r"  [\]}]", lines[k]))
    return start, end


def scene_run_spec(run: Run, n: int):
    spec = run.text("run_spec.json")
    p0, p1 = json_block(spec, "parameters")
    m0, m1 = json_block(spec, "metrics")
    h0, _ = json_block(spec, "hyperparameters")
    panels = [
        (spec[p0 : p1 + 1], f"run_spec.json  (lines {p0 + 1}–{p1 + 1})"),
        (spec[m0 : m1 + 1] + spec[h0 : h0 + 3] + ["    …"], f"run_spec.json  (lines {m0 + 1}–{h0 + 3})"),
    ]  # fmt: skip
    keys = ('"label"', '"min"', '"max"', '"name"', '"target"', '"n_particles"', '"n_generations"')
    for i in range(n):
        fig = new_fig()
        frame(
            fig,
            (4, 4),
            "run_spec.json: the settings, as plain text",
            "local",
            "Parameter ranges and targets as entered in the GUI",
            fade(n, i, 8),
        )
        for k, (part, title) in enumerate(panels):
            hl = tuple(j for j, ln in enumerate(part) if any(s in ln for s in keys))
            box = (0.02 + 0.49 * k, FULL[1], 0.47, FULL[3])
            file_panel(fig, box, title, part, 10.5, hl)
        yield to_rgb(fig)


def dry_run_excerpt(lines: list[str]) -> list[str]:
    """The plan's java line, parameters, metrics and verdict."""
    keep, section = [], None
    for ln in lines:
        if not ln.startswith(" "):
            section = ln
            if ln.startswith(("ARCADE calibration plan", "Parameters", "Metrics", "OK:")):
                keep.append(ln)
        elif section and section.startswith(("Parameters", "Metrics")):
            keep.append(ln)
        elif ln.startswith("  java"):
            keep.append(ln)
    return keep


def scene_cluster(run: Run, n: int):
    job = run.first_log.stem.split("_")[-1]
    script = [
        "# on your computer: copy the folder up",
        "$ rsync -av my_calibration/ "
        "<user>@klone.hyak.uw.edu:/gscratch/<group>/<user>/runs/my_calibration/",
        "# on the cluster",
        "$ cd /gscratch/<group>/<user>/runs/my_calibration && source env.sh",
        "$ bash run.sh --dry-run",
        *dry_run_excerpt(run.text("dry_run.txt")),
        "$ sbatch slurm_run.sh",
        f"Submitted batch job {job}",
    ]
    hl = tuple(k for k, ln in enumerate(script) if ln.startswith(("OK", "  java", "Submitted")))
    for i in range(n):
        fig = new_fig()
        frame(
            fig,
            (6, 7),
            "Copy up, check, submit one job",
            "cluster",
            "The dry run checks Java, Python and the settings before anything runs",
            fade(n, i, 8),
        )
        shown = int(len(script) * min(1, (i + 4) / (0.7 * n)))
        file_panel(fig, FULL, "terminal", script, 11.5, hl, shown, dark=True)
        yield to_rgb(fig)


def scene_log(run: Run, n: int):
    lines = run.text(str(run.log.relative_to(run.dir)))
    ess = [run.ess[g] for g in sorted(run.ess, key=natural)]
    start = next(k for k, ln in enumerate(lines) if ln.startswith("Generation-"))
    skip = ("Building tree", "written to", "summary figure", "representative", "(The")
    tail = [ln for ln in lines[start:] if ln.strip() and not ln.lstrip().startswith(skip)]
    log = ["# slurm_logs/ded_step_*.out: when each generation was analysed", *ess,
           f"$ cat slurm_logs/{run.log.name}   # the last step", "…", *tail]  # fmt: skip
    hl = tuple(
        k
        for k, ln in enumerate(log)
        if ln.lstrip().startswith(("metric", "doub", "colony", "symm"))
    )
    for i in range(n):
        fig = new_fig()
        frame(
            fig,
            (7, 8),
            f"The job logs: {run.n_generations} generations in {run.minutes} min",
            "cluster",
            "The log ends with each metric's target, the last generation and candidate 1",
            fade(n, i, 8),
        )
        shown = int(len(log) * min(1, (i + 4) / (0.6 * n)))
        file_panel(fig, FULL, "terminal", log, 11.5, hl, shown, dark=True)
        yield to_rgb(fig)


def scene_generations(run: Run, frames_per_gen: int):
    px, py = run.xy
    metric_names = list(run.targets)
    n = frames_per_gen * len(run.gens)
    for i in range(n):
        g = min(len(run.gens) - 1, i // frames_per_gen)
        df = run.gens[g]
        fig = new_fig()
        frame(
            fig,
            (7, 7),
            f"Generation {g} of {len(run.gens) - 1}: {len(df)} parameter sets",
            "cluster",
            "Each generation: simulate, score against the targets, weight, perturb",
        )
        ax = fig.add_axes((0.08, 0.17, 0.39, 0.66))
        w = df["weight"].fillna(0).to_numpy()
        size = 20 + 200 * w / max(w.max(), 1e-12)
        ax.scatter(df[px], df[py], s=size, c=PURPLE, alpha=0.5, edgecolor="white", lw=0.5)
        ax.plot(
            run.truth[px],
            run.truth[py],
            marker="*",
            ms=26,
            color=GOLD,
            mec=DEEP,
            mew=1.2,
            ls="none",
            label="generating value",
        )
        ax.set_xlim(*run.ranges[px])
        ax.set_ylim(*run.ranges[py])
        ax.set_xlabel(px, fontsize=14)
        ax.set_ylabel(py, fontsize=14)
        ax.tick_params(labelsize=12)
        ax.set_title("Particles (size = weight)", fontsize=16, loc="left")
        ax.legend(loc="upper right", frameon=False, fontsize=14)
        for k, m in enumerate(metric_names):
            axm = fig.add_axes((0.56, 0.68 - k * 0.25, 0.40, 0.15))
            vals = df[m].replace([np.inf, -np.inf], np.nan).dropna()
            first = run.gens[0][m].replace([np.inf, -np.inf], np.nan)
            lo = min(first.quantile(0.05), run.targets[m])
            hi = max(first.quantile(0.95), run.targets[m])
            pad = 0.05 * (hi - lo or 1)
            bins = np.linspace(lo - pad, hi + pad, 30)
            axm.hist(vals.clip(bins[0], bins[-1]), bins=bins, color=PURPLE, alpha=0.6)
            axm.axvline(run.targets[m], color=GOLD_DARK, lw=3)
            axm.set_yticks([])
            axm.tick_params(labelsize=12)
            axm.spines[["left", "top", "right"]].set_visible(False)
            axm.set_title(f"{m}   target {fmt(run.targets[m])}", fontsize=15, loc="left")
        yield to_rgb(fig)


def scene_tree(run: Run, n: int):
    """Open the run folder after the run, then arcade_outputs/, the last generation's
    folder and candidate 1's ARCADE output folder."""
    last = f"iter_{len(run.gens) - 1}"
    c1 = run.candidates.iloc[0]["input_folder"]
    particle = f"arcade_outputs/{last}/inputs/{c1}"
    files = run.listing(particle)
    snaps = (len(files) - 1) // (2 * run.seeds)
    finals = {"final_candidates.csv", "final_particles.csv", "final_summary.png"}
    views = [
        ("", "my_calibration", {"arcade_inputs", "arcade_outputs"}, 0.25, None, "",
         "After the run: arcade_inputs/ and arcade_outputs/ have appeared"),
        ("arcade_outputs", "my_calibration/arcade_outputs", finals, 0.25, None, "",
         "The three RESULT files are all you need to copy back"),
        (f"arcade_outputs/{last}", f"my_calibration/arcade_outputs/{last}", {"inputs"}, 0.25,
         None, "", "Each generation: its tables, and every simulation's own output"),
        (particle, f"my_calibration/arcade_outputs/{last}/inputs/{c1}", set(), 0.42, 6,
         f"…  {len(files)} files: settings + {run.seeds} seeds x {snaps} snapshots x 2"
         " (named _<seed>_<tick>)",
         f"One particle ({c1}, candidate 1): ARCADE's raw output, as JSON"),
    ]  # fmt: skip
    per = n / len(views)
    for i in range(n):
        k = min(len(views) - 1, int(i / per))
        folder, label, hl, name_w, limit, more, caption = views[k]
        rows = run.listing(folder)[:limit]
        fig = new_fig()
        frame(fig, (7, 8), "What the run writes", "cluster", caption)
        explorer(fig, run, folder, label, rows, hl, name_w=name_w, more=more)
        yield to_rgb(fig)


def scene_candidates(run: Run, n: int):
    lines = run.text("arcade_outputs/final_candidates.csv")
    header = lines[0].split(",")
    cells = [ln.split(",") for ln in lines[1:]]
    show = ["candidate", "n_particles", *run.params, *run.targets]
    hidden = [c for c in header if c not in show]
    fetch = [
        '$ rsync -av "<user>@klone.hyak.uw.edu:/gscratch/<group>/<user>/runs/my_calibration/'
        'arcade_outputs/final_*" ./',
        "final_candidates.csv  final_particles.csv  final_summary.png",
    ]
    widths = [0.075, 0.09, 0.15, 0.17, 0.19, 0.09, 0.11, 0.085]
    xs = np.concatenate([[0.02], 0.02 + np.cumsum(widths)[:-1]])
    span = sum(widths)
    for i in range(n):
        fig = new_fig()
        frame(
            fig,
            (8, 9),
            "Copy back the results: final_candidates.csv",
            "local",
            "One row per density maximum of the last generation; candidate 1 is the densest",
            fade(n, i, 8),
        )
        file_panel(fig, (0.02, 0.745, 0.96, 0.15), "terminal", fetch, 11.5, dark=True)
        x0, y0, rh = 0.02, 0.63, 0.062
        fig.text(
            x0,
            y0 + 0.035,
            "final_candidates.csv   (opened as a table; values as in the file)",
            fontsize=15,
            color=PURPLE,
            fontweight="bold",
            va="center",
        )
        rect(fig, x0, y0 - rh, span, rh, color=LAVENDER)
        for c, cx in zip(show, xs):
            fig.text(cx + 0.005, y0 - rh / 2, c, fontsize=10.5, va="center", color=DEEP,
                     fontweight="bold", family=MONO)  # fmt: skip
        for r, row in enumerate(cells):
            a = ramp(i, 6 + 4 * r)
            y = y0 - rh * (r + 1.5)
            if r == 0:
                rect(fig, x0, y - rh / 2, span, rh, color=HILITE, alpha=a)
            for c, cx in zip(show, xs):
                fig.text(cx + 0.005, y, row[header.index(c)], fontsize=13.5, va="center",
                         family=MONO, color=INK, alpha=a,
                         fontweight="bold" if r == 0 else "normal")  # fmt: skip
        for r in range(len(cells) + 2):
            rect(fig, x0, y0 - rh * r, span, 0.0012, color=GRID)
        fig.text(
            x0,
            y0 - rh * (len(cells) + 1.4),
            "also in the file: " + ", ".join(hidden),
            fontsize=13,
            color=MUTED,
            va="top",
        )
        yield to_rgb(fig)


def scene_summary(run: Run, n: int):
    summary = np.asarray(Image.open(run.dir / "arcade_outputs/final_summary.png").convert("RGB"))
    hs, ws = summary.shape[:2]
    ax_h = FULL[3]
    ax_w = ax_h * FIG_H / FIG_W * ws / hs
    for i in range(n):
        fig = new_fig()
        frame(
            fig,
            (8, 9),
            "Copy back the results: final_summary.png",
            "local",
            "Weighted histograms: parameters (blue; dotted line: template value) and metrics "
            "(green; red line: target)",
            fade(n, i, 8),
        )
        ax = fig.add_axes((0.5 - ax_w / 2, FULL[1], ax_w, ax_h))
        ax.imshow(summary, interpolation="lanczos")
        ax.axis("off")
        yield to_rgb(fig)


def scene_results(run: Run, n: int):
    c1 = run.candidates.iloc[0]
    first, last = run.gens[0], run.gens[-1]
    names = list(run.targets)
    p_err = max(abs(c1[p] - run.truth[p]) / abs(run.truth[p]) for p in run.params) * 100
    m_err = max(abs(c1[m] - run.targets[m]) / abs(run.targets[m]) for m in names) * 100
    for i in range(n):
        fig = new_fig()
        frame(
            fig,
            (9, 9),
            "Candidate 1 vs the known generating parameters",
            "local",
            f"Each parameter within {np.ceil(p_err):.0f} % of its generating value; each metric within "
            f"{np.ceil(m_err):.0f} % of its target",
            fade(n, i, 8),
        )
        a1 = ramp(i, 0, 8)
        fig.text(0.05, 0.835, "Parameters", fontsize=18, fontweight="bold", color=PURPLE, alpha=a1)
        xs = [0.05, 0.40, 0.62, 0.80]
        for x, c in zip(xs, ["", "prior range", "candidate 1", "generating value"]):
            fig.text(x, 0.78, c, fontsize=15, color=MUTED, alpha=a1)
        for k, p in enumerate(run.params):
            lo, hi = run.ranges[p]
            vals = [p, f"{fmt(lo)} – {fmt(hi)}", fmt(c1[p]), fmt(run.truth[p])]
            for x, v, col in zip(xs, vals, (INK, INK, PURPLE, GOLD_DARK)):
                fig.text(x, 0.725 - k * 0.055, v, fontsize=16, family=MONO, color=col, alpha=a1,
                         fontweight="bold" if col != INK else "normal")  # fmt: skip
        a2 = ramp(i, 0.3 * n, 8)
        fig.text(
            0.05,
            0.52,
            f"Metrics (median of {run.seeds} seeds)",
            fontsize=18,
            fontweight="bold",
            color=PURPLE,
            alpha=a2,
        )
        rng = np.random.default_rng(0)
        for k, m in enumerate(names):
            yb = 0.39 - k * 0.105
            ax = fig.add_axes((0.22, yb, 0.34, 0.07))
            ax.patch.set_alpha(0)
            v0 = first[m].replace([np.inf, -np.inf], np.nan).dropna()
            v1 = last[m].replace([np.inf, -np.inf], np.nan).dropna()
            lo = min(v0.quantile(0.05), run.targets[m], c1[m])
            hi = max(v0.quantile(0.95), run.targets[m], c1[m])
            pad = 0.06 * (hi - lo or 1)
            ax.set_xlim(lo - pad, hi + pad)
            ax.set_ylim(-1, 1)
            jitter0 = 0.45 + 0.25 * rng.uniform(-1, 1, len(v0))
            jitter1 = -0.45 + 0.25 * rng.uniform(-1, 1, len(v1))
            ax.scatter(
                v0.clip(lo - pad, hi + pad), jitter0, s=10, color="#b9b3c6", alpha=0.7 * a2, lw=0
            )
            ax.scatter(
                v1.clip(lo - pad, hi + pad), jitter1, s=10, color=PURPLE, alpha=0.6 * a2, lw=0
            )
            ax.axvline(run.targets[m], color=GOLD_DARK, lw=3, alpha=a2)
            ax.plot(c1[m], 0, marker="*", ms=20, color=GOLD, mec=DEEP, ls="none", alpha=a2)
            ax.set_yticks([])
            for sp in ("left", "top", "right"):
                ax.spines[sp].set_visible(False)
            ax.spines["bottom"].set_alpha(a2)
            ax.tick_params(axis="x", labelsize=11, colors=(0.3, 0.3, 0.3, a2))
            fig.text(
                0.05, yb + 0.035, m, fontsize=16, family=MONO, color=INK, alpha=a2, va="center"
            )
            err = abs(c1[m] - run.targets[m]) / abs(run.targets[m]) * 100
            fig.text(
                0.595,
                yb + 0.035,
                f"target {fmt(run.targets[m]):>5}  cand. 1 {fmt(c1[m]):>5}  {err:3.1f} % off",
                fontsize=15,
                family=MONO,
                color=INK,
                alpha=a2,
                va="center",
            )
        a3 = ramp(i, 0.45 * n, 8)
        legend = [
            ("#9a93aa", "●", "generation 0"),
            (PURPLE, "●", f"generation {len(run.gens) - 1}"),
            (GOLD_DARK, "|", "target"),
            (GOLD_DARK, "★", "candidate 1"),
        ]
        for k, (c, sym, lab) in enumerate(legend):
            fig.text(0.22 + k * 0.17, 0.105, f"{sym} {lab}", color=c, fontsize=15, alpha=a3)
        yield to_rgb(fig)


# ------------------------------------------------------------------------------ main
def build_scenes(run: Run, screens: Path) -> list:
    shots = [
        np.asarray(Image.open(screens / f"gui_screen{k}.png").convert("RGB")) for k in (1, 2, 3)
    ]
    hp = run.spec["hyperparameters"]
    ticked = [(29, y, 936, y + 23) for y in (346, 370, 394)]  # sorted ticked-first
    ded = (
        f"DED settings: the paper uses 1024 particles; this demo "
        f"{hp['n_particles']}, done in {run.minutes} min"
    )
    return [
        scene_intro(run, int(6 * FPS)),
        scene_template(run, int(4 * FPS)),
        scene_screen(
            shots[0],
            (3, 3),
            "GUI screen 1: template, parameters",
            [
                ("required", "The ARCADE template and JAR", [(22, 126, 872, 178)]),
                (
                    "required",
                    "Tick the parameters to calibrate; Min and Max are their "
                    "range (default 0.5x to 1.5x)",
                    ticked,
                ),
                (
                    "optional",
                    f"ARCADE settings, read from the template; click to unfold "
                    f"(this demo: {run.seeds} seeds instead of 10, to save time)",
                    [(10, 236, 970, 271)],
                ),
            ],
            int(7.5 * FPS),
            "Every number in the template is listed; unticked parameters keep their value",
        ),
        scene_screen(
            shots[1],
            (3, 3),
            "GUI screen 2: target metrics",
            [
                ("required", "Tick the metrics and type each target", [(28, 147, 334, 202)]),
                ("optional", "Your own metrics, as a Python file", [(10, 367, 970, 402)]),
            ],
            int(5 * FPS),
            "Each metric is the median across a parameter set's seeds",
        ),
        scene_screen(
            shots[2],
            (3, 4),
            "GUI screen 3: DED settings, export",
            [
                (
                    "required",
                    "The run folder, and where it runs",
                    [(20, 126, 956, 178)],
                ),
                (
                    "required",
                    "Your Slurm account (env.sh is prefilled)",
                    [(20, 214, 956, 240)],
                ),
                ("optional", ded, [(10, 368, 970, 444)]),
                (
                    "action",
                    "Export writes the run folder",
                    [(792, 541, 952, 575)],
                ),
            ],
            int(9 * FPS),
            "Folded sections hold the defaults; unfold one to change it",
        ),
        scene_export_dir(run, int(4.5 * FPS)),
        scene_run_spec(run, int(4 * FPS)),
        scene_cluster(run, int(5 * FPS)),
        scene_generations(run, int(1.3 * FPS)),
        scene_log(run, int(4 * FPS)),
        scene_tree(run, int(10 * FPS)),
        scene_candidates(run, int(5 * FPS)),
        scene_summary(run, int(3 * FPS)),
        scene_results(run, int(7 * FPS)),
    ]


def main(run_dir: Path, screens: Path, demo_json: Path, out_dir: Path, preview: bool) -> None:
    run = Run(run_dir, json.loads(demo_json.read_text()))
    out_dir.mkdir(parents=True, exist_ok=True)
    scenes = build_scenes(run, screens)
    if preview:
        for s, scene in enumerate(scenes):
            imgs = list(scene)
            for tag, k in (("a", len(imgs) // 6), ("b", len(imgs) - 8)):
                Image.fromarray(imgs[k]).save(out_dir / f"scene{s:02d}_{tag}.png")
        print(f"saved previews in {out_dir}")
        return
    mp4 = out_dir / "ded_demo.mp4"
    cmd = [ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24"]
    cmd += ["-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264"]
    cmd += ["-pix_fmt", "yuv420p", "-crf", "28", "-preset", "slow", "-movflags", "+faststart"]
    proc = subprocess.Popen([*cmd, str(mp4)], stdin=subprocess.PIPE)
    n = 0
    for scene in scenes:
        for img in scene:
            proc.stdin.write(img.tobytes())
            n += 1
    proc.stdin.close()
    proc.wait()
    print(f"saved {mp4} ({n / FPS:.1f} s, {mp4.stat().st_size / 1e6:.1f} MB)")
    gif = out_dir / "ded_demo.gif"
    palette = (
        "fps=6,scale=960:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=64"
        "[p];[b][p]paletteuse=dither=none"
    )
    subprocess.run(
        [ffmpeg_exe(), "-y", "-loglevel", "error", "-i", str(mp4), "-vf", palette, str(gif)],
        check=True,
    )
    print(f"saved {gif} ({gif.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a != "--preview"]
    main(*(Path(a) for a in args[:4]), preview="--preview" in sys.argv)
