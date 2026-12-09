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
    ClusterSettings,
    java_xmx_memory_problem,
    load_spec,
    normalize_java_xmx,
    save_spec,
)


def test_normalize_java_xmx():
    assert normalize_java_xmx("4096m") == "4096m"
    assert normalize_java_xmx("-Xmx4g") == "4g"
    assert normalize_java_xmx(" -xmx 3g ") == "3g"
    assert normalize_java_xmx("  ") is None
    assert normalize_java_xmx(None) is None


def test_environment_does_not_set_the_heap(monkeypatch):
    monkeypatch.setenv("DED_JAVA_XMX", "2048m")
    cmd = rs.arcade_java_command("a.jar", "in.xml", "out")
    assert not any(part.startswith("-Xmx") for part in cmd)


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
    assert java_xmx_problem("3072M") is None
    assert java_xmx_problem("4 G") is not None
    assert java_xmx_problem("big") is not None
    # A bare number is bytes to the JVM ("Too small maximum heap"), so a unit is required.
    assert java_xmx_problem("4096") is not None
    assert java_xmx_problem("4t") is not None


def test_java_xmx_memory_problem_against_memory_per_cpu():
    assert java_xmx_memory_problem(None, "4G") is None
    assert java_xmx_memory_problem("3g", "4G") is None
    assert java_xmx_memory_problem("3500m", "4G") is None
    assert java_xmx_memory_problem("4096m", "4G") is not None  # no room left beyond the heap
    assert java_xmx_memory_problem("-Xmx5g", "4G") is not None
    assert java_xmx_memory_problem("4g", "4096") is not None  # Slurm: a bare number is MB
    assert java_xmx_memory_problem("4g", "8G") is None
    assert java_xmx_memory_problem("bad", "4G") is None  # reported by java_xmx_problem instead
    assert java_xmx_memory_problem("4g", "") is None  # memory left to fill in on the cluster


def _spec(java_xmx, mem_per_cpu):
    return build_spec(
        template_path="t.xml",
        jar_path="a.jar",
        simulation=SimulationSettings(seeds=1, ticks=1440, interval=720, radius=8, margin=2),
        parameters=[ParameterSpec("population:x:A", "A", 1.0, 0.5, 1.5)],
        metrics=[MetricSpec("n_cells", "builtin", 10.0)],
        cluster=ClusterSettings(mem_per_cpu=mem_per_cpu),
        java_xmx=java_xmx,
    )


def test_heap_not_below_memory_per_cpu_is_invalid():
    assert not any("-Xmx" in p for p in _spec("3g", "4G").validate())
    assert any("-Xmx4g" in p and "4G" in p for p in _spec("4g", "4G").validate())
    assert any("-Xmx4096G" in p for p in _spec("4096G", "4G").validate())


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
        java_xmx=" -Xmx3g ",
    )
    assert set_heap.java_xmx == "3g"  # stored without the -Xmx prefix
    assert set_heap.validate() == []
