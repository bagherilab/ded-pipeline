"""One-page summary figure of a finished GUI run (``final_summary.png``).

Top rows: the random-forest-weighted distribution of every perturbed parameter in the
final generation, drawn over its uniform prior range, with the template value marked.
Bottom rows: the weighted distribution of every target statistic, with its target marked.
The weights come from a sampler without the proposal-density correction, so the figure
shows a weighted particle set, not a calibrated posterior.
"""

from __future__ import annotations

import math
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd

from inverse_design.gui.spec import RunSpec

N_COLS = 4
N_BINS = 20
PARAM_COLOR = "#4C72B0"
METRIC_COLOR = "#55A868"
MARK_COLOR = "#C44E52"  # a metric's target
TEMPLATE_COLOR = "#555555"  # a parameter's template value: a reference, not a target
TITLE_FONTSIZE = 10
# Characters of the 10-pt title that fit one inch of figure width (DejaVu Sans, with margin).
TITLE_CHARS_PER_INCH = 11


def _finite(values: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    keep = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    return values[keep], weights[keep]


def _weighted_hist(ax, values, weights, color, value_range=None) -> bool:
    """Draw a weighted histogram; False (and a note) when nothing finite is left."""
    v, w = _finite(values, weights)
    if v.size == 0:
        ax.text(0.5, 0.5, "no valid values", ha="center", va="center", transform=ax.transAxes)
        return False
    if value_range is not None and value_range[1] > value_range[0]:
        bins = np.linspace(value_range[0], value_range[1], N_BINS + 1)
    else:
        bins = N_BINS
    ax.hist(v, bins=bins, weights=w / w.sum(), color=color, alpha=0.85, edgecolor="white")
    return True


def _wrap_title(sentences: list[str], fig_width: float) -> str:
    """Break each sentence into lines that fit a figure ``fig_width`` inches wide."""
    chars = max(20, int(fig_width * TITLE_CHARS_PER_INCH))
    return "\n".join(line for s in sentences for line in textwrap.wrap(s, chars))


def write_summary_figure(spec: RunSpec, particles: pd.DataFrame, out_path: Path) -> Path:
    """Write the summary PNG for ``particles`` (rows of final_particles.csv); return its path."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from inverse_design.rf.smc_provenance import effective_sample_size

    weights = particles["weight"].to_numpy(dtype=float)
    n_cols = max(1, min(N_COLS, max(len(spec.parameters), len(spec.metrics))))
    n_rows_param = math.ceil(len(spec.parameters) / n_cols)
    n_rows_metric = math.ceil(len(spec.metrics) / n_cols)
    n_rows = max(n_rows_param + n_rows_metric, 1)
    fig_width = 3.4 * n_cols

    g = int(particles["generation"].iloc[0]) if len(particles) else 0
    _, w = _finite(weights, weights)
    ess = effective_sample_size(w) if w.size else float("nan")
    title = _wrap_title(
        [
            f"Generation-{g} particle set with random-forest weights "
            f"({len(particles)} particles, ESS {ess:.1f})",
            "Weights omit the proposal-density correction; not calibrated posterior probabilities.",
        ],
        fig_width,
    )
    height = 2.6 * n_rows + 0.4 + 0.2 * (title.count("\n") + 1)
    fig, axes = plt.subplots(
        n_rows, n_cols, figsize=(fig_width, height), squeeze=False, layout="constrained"
    )

    for i, p in enumerate(spec.parameters):
        ax = axes[i // n_cols][i % n_cols]
        values = particles[p.label].to_numpy(dtype=float)
        _weighted_hist(ax, values, weights, PARAM_COLOR, (p.min, p.max))
        ax.axvline(
            p.xml_value,
            color=TEMPLATE_COLOR,
            linestyle=":",
            linewidth=1.4,
            label=f"template {p.xml_value:g}",
        )
        ax.set_xlim(p.min, p.max)
        ax.set_title(p.label, fontsize=9)
        ax.set_xlabel("value", fontsize=8)
        ax.legend(fontsize=7, frameon=False, loc="best")

    for j, m in enumerate(spec.metrics):
        k = n_rows_param * n_cols + j
        ax = axes[k // n_cols][k % n_cols]
        values = particles[m.name].to_numpy(dtype=float) if m.name in particles else np.array([])
        w = weights if values.size else np.array([])
        _weighted_hist(ax, values, w, METRIC_COLOR)
        ax.axvline(
            m.target, color=MARK_COLOR, linestyle="--", linewidth=1.2, label=f"target {m.target:g}"
        )
        ax.set_title(m.name, fontsize=9)
        ax.set_xlabel("metric value", fontsize=8)
        ax.legend(fontsize=7, frameon=False, loc="best")

    used = {(i // n_cols, i % n_cols) for i in range(len(spec.parameters))}
    used |= {
        ((n_rows_param * n_cols + j) // n_cols, (n_rows_param * n_cols + j) % n_cols)
        for j in range(len(spec.metrics))
    }
    for r in range(n_rows):
        for c in range(n_cols):
            if (r, c) not in used:
                axes[r][c].set_visible(False)
            else:
                axes[r][c].tick_params(labelsize=7)
                axes[r][c].set_ylabel("weight", fontsize=8)

    fig.suptitle(title, fontsize=TITLE_FONTSIZE)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path
