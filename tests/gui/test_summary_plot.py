"""``final_summary.png``: the title must fit the figure, however few panels it has."""

from __future__ import annotations

import pandas as pd
import pytest

from inverse_design.gui import summary_plot
from inverse_design.gui.spec import MetricSpec, ParameterSpec, RunSpec


def _spec(n_params: int, n_metrics: int) -> RunSpec:
    spec = RunSpec.__new__(RunSpec)
    spec.parameters = [
        ParameterSpec(f"k{i}", f"PARAMETER_{i}_MU", 637.0, 318.5, 955.5) for i in range(n_params)
    ]
    spec.metrics = [MetricSpec(f"metric_{j}", "builtin", 50.0) for j in range(n_metrics)]
    return spec


@pytest.mark.parametrize("n_params,n_metrics", [(1, 1), (2, 1), (4, 3)])
def test_title_fits_the_figure(tmp_path, monkeypatch, n_params, n_metrics):
    import matplotlib.pyplot as plt

    spec = _spec(n_params, n_metrics)
    rows = {p.label: [500.0, 900.0, 700.0] for p in spec.parameters}
    rows |= {m.name: [49.0, 50.0, 51.0] for m in spec.metrics}
    particles = pd.DataFrame({"generation": [4] * 3, "weight": [0.2, 0.5, 0.3], **rows})

    seen = {}
    monkeypatch.setattr(plt, "close", lambda fig: seen.setdefault("fig", fig))
    summary_plot.write_summary_figure(spec, particles, tmp_path / "final_summary.png")

    fig = seen["fig"]
    fig.canvas.draw()
    box = fig._suptitle.get_window_extent()
    width, height = fig.bbox.width, fig.bbox.height
    assert box.x0 >= 0 and box.x1 <= width, (box, width)
    assert box.y1 <= height, (box, height)
    assert "not calibrated posterior probabilities" in fig._suptitle.get_text().replace("\n", " ")


def test_template_line_is_not_drawn_like_a_target(tmp_path, monkeypatch):
    import matplotlib.pyplot as plt

    spec = _spec(1, 1)
    particles = pd.DataFrame(
        {
            "generation": [4] * 3,
            "weight": [0.2, 0.5, 0.3],
            "PARAMETER_0_MU": [500.0, 900.0, 700.0],
            "metric_0": [49.0, 50.0, 51.0],
        }
    )
    seen = {}
    monkeypatch.setattr(plt, "close", lambda fig: seen.setdefault("fig", fig))
    summary_plot.write_summary_figure(spec, particles, tmp_path / "final_summary.png")

    param_ax, metric_ax = [ax for ax in seen["fig"].axes if ax.get_visible()]
    (template,) = param_ax.get_lines()
    (target,) = metric_ax.get_lines()
    assert template.get_label() == "template 637"
    assert target.get_label() == "target 50"
    assert template.get_color() != target.get_color()
    assert template.get_linestyle() != target.get_linestyle()
    assert [t.get_text() for t in param_ax.get_legend().get_texts()] == ["template 637"]
    assert [t.get_text() for t in metric_ax.get_legend().get_texts()] == ["target 50"]
