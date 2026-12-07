"""Java -Xmx configuration for ARCADE simulations."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from inverse_design.examples import run_simulations as rs
from inverse_design.gui.export import build_spec
from inverse_design.gui.spec import (
    DEFAULT_JAVA_XMX,
    EXAMPLE_JAVA_XMX,
    MetricSpec,
    ParameterSpec,
    SimulationSettings,
    java_xmx_problem,
    load_spec,
    save_spec,
)


def test_normalize_and_resolve_java_xmx(monkeypatch):
    assert rs.normalize_java_xmx("4096m") == "4096m"
    assert rs.normalize_java_xmx("-Xmx4g") == "4g"
    assert rs.normalize_java_xmx("  ") is None
    assert rs.normalize_java_xmx(None) is None

    monkeypatch.delenv(rs.JAVA_XMX_ENV, raising=False)
    assert rs.resolve_java_xmx(None) is None
    monkeypatch.setenv(rs.JAVA_XMX_ENV, "2048m")
    assert rs.resolve_java_xmx(None) == "2048m"
    assert rs.resolve_java_xmx("4096m") == "4096m"  # explicit wins
    assert rs.resolve_java_xmx("") is None  # explicit empty wins over env


def test_arcade_java_command_includes_xmx_when_set():
    cmd = rs.arcade_java_command("a.jar", "in.xml", "out", java_xmx="4096m")
    assert cmd[:4] == ["java", "-Xmx4096m", "-Djava.awt.headless=true", "-cp"]
    assert cmd[-4:] == ["arcade.core.ARCADE", "patch", "in.xml", "out"]

    bare = rs.arcade_java_command("a.jar", "in.xml", "out", java_xmx="")
    assert bare[0] == "java" and bare[1] == "-Djava.awt.headless=true"
    assert not any(part.startswith("-Xmx") for part in bare)


def test_java_xmx_problem():
    assert java_xmx_problem(None) is None
    assert java_xmx_problem("") is None
    assert java_xmx_problem(EXAMPLE_JAVA_XMX) is None
    assert java_xmx_problem("-Xmx4g") is None
    assert java_xmx_problem("4 G") is not None
    assert java_xmx_problem("big") is not None


def test_run_spec_defaults_and_round_trips(tmp_path: Path):
    assert DEFAULT_JAVA_XMX is None
    spec = build_spec(
        template_path="t.xml",
        jar_path="a.jar",
        simulation=SimulationSettings(seeds=1, ticks=1440, interval=720, radius=8, margin=2),
        parameters=[ParameterSpec("population:x:A", "A", 1.0, 0.5, 1.5)],
        metrics=[MetricSpec("n_cells", "builtin", 10.0)],
    )
    assert spec.java_xmx is None
    path = tmp_path / "run_spec.json"
    save_spec(spec, path)
    assert json.loads(path.read_text())["java_xmx"] is None
    assert load_spec(path).java_xmx is None

    # Old specs without the field keep the null default.
    raw = json.loads(path.read_text())
    del raw["java_xmx"]
    path.write_text(json.dumps(raw))
    assert load_spec(path).java_xmx is None

    set_heap = build_spec(
        template_path="t.xml",
        jar_path="a.jar",
        simulation=SimulationSettings(seeds=1, ticks=1440, interval=720, radius=8, margin=2),
        parameters=[ParameterSpec("population:x:A", "A", 1.0, 0.5, 1.5)],
        metrics=[MetricSpec("n_cells", "builtin", 10.0)],
        java_xmx=EXAMPLE_JAVA_XMX,
    )
    assert set_heap.java_xmx == EXAMPLE_JAVA_XMX
