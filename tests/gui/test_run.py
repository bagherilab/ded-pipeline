"""Tests for the GUI runner (``inverse_design.gui.run``) with a fake ARCADE model."""

from __future__ import annotations

import os

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from inverse_design.gui import _runner_core as core
from inverse_design.gui import metrics_plugin, xml_template
from inverse_design.gui import run as gui_run
from inverse_design.gui.spec import (
    ClusterSettings,
    Hyperparameters,
    MetricSpec,
    ParameterSpec,
    RunSpec,
    SimulationSettings,
    load_spec,
    save_spec,
)

VOLUME_KEY = "population:cancerous:CELL_VOLUME.MU"
ACCURACY_KEY = "population:cancerous:ACCURACY"
BOUNDS = {"CELL_VOLUME_MU": (1000.0, 3000.0), "ACCURACY": (0.2, 1.0)}

TEMPLATE = """<set prefix="t_">
    <series name="grid" start="0" end="1" ticks="2880" interval="720" radius="5" margin="1">
        <agents><populations><population id="cancerous" init="7" class="cancer">
            <population.parameter id="CELL_VOLUME" value="NORMAL(MU=2250,SIGMA=200)" />
            <population.parameter id="ACCURACY" value="0.8" />
        </population></populations></agents>
    </series>
</set>
"""


class FakeArcade:
    """Stands in for xml writing, ARCADE and the metric plugin."""

    def __init__(self) -> None:
        self.simulated: list[tuple[str, int]] = []
        self.metric_calls = 0

    def write_particle_xml(self, template_path, out_path, values, simulation) -> None:
        end = simulation.seed_start + simulation.seeds - 1
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        Path(out_path).write_text(
            f'<set><series name="grid" start="{simulation.seed_start}" end="{end}" '
            f'ticks="{simulation.ticks}" interval="{simulation.interval}"></series>'
            f"<!--{json.dumps(dict(values))}--></set>\n"
        )

    def simulate(
        self, inputs_dir, output_dir, jar_path, indices, n_cpu, java_xmx=None
    ) -> None:
        self.last_java_xmx = java_xmx
        for i in indices:
            xml = (Path(inputs_dir) / f"input_{i}.xml").read_text()
            values = json.loads(re.search(r"<!--(.*)-->", xml).group(1))
            end = int(re.search(r'end="(\d+)"', xml).group(1))
            ticks = int(re.search(r'ticks="(\d+)"', xml).group(1))
            sim = Path(output_dir) / "inputs" / f"input_{i}"
            sim.mkdir(parents=True, exist_ok=True)
            (sim / "values.json").write_text(json.dumps(values))
            (sim / f"t_grid_{end:04d}_{ticks:06d}.LOCATIONS.json").write_text("[]")
            self.simulated.append((Path(output_dir).name, i))

    def compute(self, sim_folder, builtin_names, custom_file=None, custom_names=None) -> dict:
        self.metric_calls += 1
        v = json.loads((Path(sim_folder) / "values.json").read_text())
        vol, acc = v[VOLUME_KEY], v[ACCURACY_KEY]
        noise = (hash(Path(sim_folder).name) % 100) / 1000.0
        out = {}
        if "growth" in builtin_names:
            out.update(growth=vol / 1000.0 + noise, growth_std=0.1 + acc)
        if custom_names and "spread" in custom_names:
            out.update(spread=acc * 2.0, spread_std=acc / 10.0 + noise)
        return out


@pytest.fixture
def fake(monkeypatch) -> FakeArcade:
    fake = FakeArcade()
    monkeypatch.setattr(xml_template, "write_particle_xml", fake.write_particle_xml)
    monkeypatch.setattr(metrics_plugin, "compute_particle_metrics", fake.compute)
    monkeypatch.setattr(core, "simulate_particles", fake.simulate)
    monkeypatch.setattr(core, "find_java", lambda: "/usr/bin/java")
    monkeypatch.setattr(core, "java_version", lambda java: 17)
    monkeypatch.setattr(core, "validate_against_plugins", lambda spec: [])
    return fake


def make_spec(run_dir: Path, n_particles: int = 16, n_generations: int = 2) -> Path:
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "template.xml").write_text(TEMPLATE)
    (run_dir / "arcade.jar").write_bytes(b"")
    (run_dir / "custom_metrics.py").write_text("def spread(seed):\n    return 0.0\n")
    spec = RunSpec(
        template_path="template.xml",
        jar_path="arcade.jar",
        simulation=SimulationSettings(seeds=2, ticks=2880, interval=720, radius=5, margin=1),
        parameters=[
            ParameterSpec(VOLUME_KEY, "CELL_VOLUME_MU", 2250.0, *BOUNDS["CELL_VOLUME_MU"]),
            ParameterSpec(ACCURACY_KEY, "ACCURACY", 0.8, *BOUNDS["ACCURACY"]),
        ],
        metrics=[
            MetricSpec("growth", "builtin", 2.0),
            MetricSpec("spread_std", "custom", 0.07),
        ],
        hyperparameters=Hyperparameters(
            n_particles=n_particles,
            n_generations=n_generations,
            n_trees=10,
            min_samples_leaf=3,
            n_cpu=1,
        ),
        custom_metrics_file="custom_metrics.py",
    )
    path = run_dir / "run_spec.json"
    save_spec(spec, path)
    return path


def test_full_run_layout_and_prior_box(tmp_path, fake, capsys):
    spec_path = make_spec(tmp_path / "run")
    final = gui_run.run(load_spec(spec_path))
    out_root = tmp_path / "run" / "arcade_outputs"
    in_root = tmp_path / "run" / "arcade_inputs"
    assert final == out_root / "final_particles.csv"

    labels = ["CELL_VOLUME_MU", "ACCURACY"]
    for g in (0, 1):
        assert len(list((in_root / f"iter_{g}" / "inputs").glob("input_*.xml"))) == 16
        params = pd.read_csv(out_root / f"iter_{g}" / "all_param_df.csv")
        assert list(params.columns) == labels + ["input_folder"]
        assert list(params["input_folder"]) == [f"input_{i}" for i in range(1, 17)]
        for label, (lo, hi) in BOUNDS.items():
            assert params[label].between(lo, hi).all(), (g, label)
        metrics = pd.read_csv(out_root / f"iter_{g}" / "final_metrics.csv")
        assert {"growth", "growth_std", "spread", "spread_std"} <= set(metrics.columns)
        assert metrics.columns[-1] == "input_folder"
        weights = pd.read_csv(out_root / f"iter_{g}" / "weights.csv")
        assert len(weights) == 16 and np.isclose(weights["weight"].sum(), 1.0)
        assert (out_root / f"iter_{g}" / "ess.json").exists()
    lineage = pd.read_csv(in_root / "iter_1" / "lineage.csv")
    assert len(lineage) == 16 and lineage["parent_input_index"].between(1, 16).all()
    # Generation 1 was drawn by the kernel, not copied from generation 0.
    p0 = pd.read_csv(out_root / "iter_0" / "all_param_df.csv")[labels].to_numpy()
    p1 = pd.read_csv(out_root / "iter_1" / "all_param_df.csv")[labels].to_numpy()
    assert not np.allclose(np.sort(p0, axis=0), np.sort(p1, axis=0))

    assert json.loads((out_root / "param_columns.json").read_text()) == {
        "CELL_VOLUME_MU": VOLUME_KEY,
        "ACCURACY": ACCURACY_KEY,
    }
    assert json.loads((out_root / "targets.json").read_text()) == {
        "growth": 2.0,
        "spread_std": 0.07,
    }
    particles = pd.read_csv(final)
    assert list(particles.columns) == [
        "generation",
        "input_folder",
        *labels,
        "weight",
        "growth",
        "spread_std",
    ]
    assert (particles["generation"] == 1).all() and len(particles) == 16
    assert len(fake.simulated) == 32

    printed = capsys.readouterr().out
    assert "final_particles.csv" in printed and "growth" in printed
    assert "posterior" not in printed.lower()
    summary = out_root / gui_run.FINAL_SUMMARY_PNG
    assert summary.is_file() and summary.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert "summary figure" in printed

    candidates = pd.read_csv(out_root / "final_candidates.csv")
    assert len(candidates) >= 1 and list(candidates["candidate"]) == list(
        range(1, len(candidates) + 1)
    )
    assert set(candidates["input_folder"]) <= set(particles["input_folder"])
    assert "representative parameter sets" in printed and "candidate 1" in printed


def test_candidates_error_only_warns(tmp_path, fake, monkeypatch, caplog):
    def boom(*args, **kwargs):
        raise RuntimeError("no candidates")

    monkeypatch.setattr(gui_run, "find_candidates", boom)
    final = gui_run.run(load_spec(make_spec(tmp_path / "run")))
    assert final.is_file()
    assert not (final.parent / "final_candidates.csv").exists()
    assert "Could not write" in caplog.text


def test_summary_figure_error_only_warns(tmp_path, fake, monkeypatch, caplog):
    from inverse_design.gui import summary_plot

    def boom(*_args, **_kwargs):
        raise RuntimeError("no display")

    monkeypatch.setattr(summary_plot, "write_summary_figure", boom)
    spec_path = make_spec(tmp_path / "run", n_generations=1)
    final = gui_run.run(load_spec(spec_path))
    assert final.is_file()
    assert not (final.parent / gui_run.FINAL_SUMMARY_PNG).exists()
    assert "no display" in caplog.text


def test_summary_figure_handles_missing_and_nan_metrics(tmp_path):
    from inverse_design.gui.summary_plot import write_summary_figure

    spec = load_spec(make_spec(tmp_path / "run"))
    particles = pd.DataFrame(
        {
            "generation": [3, 3, 3],
            "CELL_VOLUME_MU": [1500.0, 2000.0, 2500.0],
            "ACCURACY": [0.3, 0.5, np.nan],
            "weight": [0.2, 0.0, 0.8],
            "growth": [np.nan, np.nan, np.nan],  # every value invalid; spread_std absent
        }
    )
    out = write_summary_figure(spec, particles, tmp_path / "fig" / "s.png")
    assert out.is_file() and out.stat().st_size > 0


def test_prepare_only_points_to_slurm_run(tmp_path, fake, capsys):
    run_dir = tmp_path / "run"
    spec_path = make_spec(run_dir, n_particles=20, n_generations=1)
    gui_run.run(load_spec(spec_path), prepare_only=True)
    assert "sbatch slurm_run.sh" in capsys.readouterr().out
    status = (run_dir / "arcade_outputs" / "run_status.txt").read_text()
    assert "state: waiting" in status and "20 simulations pending" in status


def test_split_over_nodes():
    from inverse_design.gui.slurm_chain import split_over_nodes

    assert split_over_nodes(range(1, 11), 3, 2) == [[1, 4, 7, 10], [2, 5, 8], [3, 6, 9]]
    # Too little work for every node to be busy: fewer nodes.
    assert split_over_nodes([4, 9, 2], 8, 2) == [[2, 9], [4]]
    assert split_over_nodes([], 4, 32) == []
    assert ClusterSettings(total_cpus=100).n_nodes(32) == 4
    assert ClusterSettings(total_cpus=8).n_nodes(32) == 1


class FakeSbatch:
    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def __call__(self, args, run_dir) -> str:
        self.calls.append(list(args))
        return str(100 + len(self.calls))


def _with_cluster(spec_path: Path, **kwargs) -> Path:
    spec = load_spec(spec_path)
    spec.cluster = ClusterSettings(**kwargs)
    save_spec(spec, spec_path)
    return spec_path


def _run_chain(spec_path: Path, sbatch: FakeSbatch, max_steps: int = 20) -> list[int]:
    """Play Slurm: run each step job, then every node of the array it submitted."""
    from inverse_design.gui import slurm_chain

    layout = core.GuiRunLayout.from_spec(load_spec(spec_path))
    codes = []
    for _ in range(max_steps):
        n_calls = len(sbatch.calls)
        codes.append(gui_run.main([str(spec_path), "--slurm-step", "-q"]))
        if len(sbatch.calls) == n_calls:  # nothing submitted: finished or failed
            return codes
        array_args, step_args = sbatch.calls[-2:]
        assert array_args[0].startswith("--array=0-") and array_args[1] == "slurm_array.sh"
        assert step_args == ["--dependency=afterany:" + str(100 + n_calls + 1), "slurm_run.sh"]
        g = int(array_args[2])
        n_nodes = int(array_args[0].split("-")[-1]) + 1
        assert len(json.loads(slurm_chain.plan_path(layout, g).read_text())["nodes"]) == n_nodes
        for node in range(n_nodes):
            slurm_chain.run_node(spec_path, g, node)
    raise AssertionError("the chain did not finish")


def test_slurm_chain_matches_one_node_run(tmp_path, fake, monkeypatch):
    from inverse_design.gui import slurm_chain

    sbatch = FakeSbatch()
    monkeypatch.setattr(slurm_chain, "_sbatch", sbatch)
    spec_path = _with_cluster(make_spec(tmp_path / "chain"), total_cpus=5)
    codes = _run_chain(spec_path, sbatch)
    assert codes == [0, 0, 0] and len(sbatch.calls) == 4  # 2 generations: array + step each
    assert [c[0] for c in sbatch.calls[::2]] == ["--array=0-4", "--array=0-4"]  # 5 nodes x 1 CPU
    out = tmp_path / "chain" / "arcade_outputs"
    assert "state: finished" in (out / "run_status.txt").read_text()
    assert (out / "final_candidates.csv").is_file()
    assert sorted(fake.simulated) == sorted({*fake.simulated})  # each simulation ran once

    one_node = gui_run.run(load_spec(make_spec(tmp_path / "one")))
    pd.testing.assert_frame_equal(pd.read_csv(out / "final_particles.csv"), pd.read_csv(one_node))


def test_step_cpus_do_not_change_the_node_split(tmp_path, fake, monkeypatch):
    """slurm_run.sh passes the step job's own CPUs as --n-cpu; nodes keep the spec's n_cpu."""
    from inverse_design.gui import slurm_chain

    sbatch = FakeSbatch()
    monkeypatch.setattr(slurm_chain, "_sbatch", sbatch)
    spec_path = _with_cluster(make_spec(tmp_path / "run"), total_cpus=8)
    spec = load_spec(spec_path)
    spec.hyperparameters.n_cpu = 2  # 16 simulations, 8 CPUs at once: 4 nodes x 2 CPUs
    save_spec(spec, spec_path)
    assert gui_run.main([str(spec_path), "--slurm-step", "--n-cpu", "1", "-q"]) == 0
    assert sbatch.calls[0][0] == "--array=0-3"
    assert load_spec(spec_path).hyperparameters.n_cpu == 2


def test_nodes_compute_metrics_so_the_step_does_not(tmp_path, fake, monkeypatch):
    """Each node computes its own simulations' metrics; the step only reads them."""
    from inverse_design.gui import slurm_chain

    sbatch = FakeSbatch()
    monkeypatch.setattr(slurm_chain, "_sbatch", sbatch)
    spec_path = _with_cluster(make_spec(tmp_path / "chain"), total_cpus=4)
    assert _run_chain(spec_path, sbatch) == [0, 0, 0]
    assert fake.metric_calls == len(fake.simulated) == 32  # once per simulation, in a node
    cache = tmp_path / "chain" / "arcade_outputs" / "iter_1" / core.METRICS_CACHE_DIR
    assert len(list(cache.glob("input_*.json"))) == 16

    one_node = gui_run.run(load_spec(make_spec(tmp_path / "one")))
    out = tmp_path / "chain" / "arcade_outputs"
    pd.testing.assert_frame_equal(pd.read_csv(out / "final_particles.csv"), pd.read_csv(one_node))
    for g in (0, 1):
        pd.testing.assert_frame_equal(
            pd.read_csv(out / f"iter_{g}" / "final_metrics.csv"),
            pd.read_csv(tmp_path / "one" / "arcade_outputs" / f"iter_{g}" / "final_metrics.csv"),
        )


def test_metrics_cache_is_ignored_when_its_inputs_change(tmp_path, fake):
    spec_path = make_spec(tmp_path / "run", n_generations=1)
    spec = load_spec(spec_path)
    layout = core.GuiRunLayout.from_spec(spec)
    gui_run.run(spec, prepare_only=True)
    fake.simulate(layout.iter_in(0) / "inputs", layout.iter_out(0), None, [1], 1)
    builtin, custom = core.metric_requests(spec.metrics)
    custom_file = spec.resolve(spec.custom_metrics_file)
    folder, xml = layout.sim_dir(0, 1), layout.input_xml(0, 1)

    def table():
        return core.compute_metrics_table([folder], [xml], builtin, custom_file, custom, [], 1)

    assert core.cache_metrics([folder], [xml], builtin, custom_file, custom, 1) == 1
    calls = fake.metric_calls
    first = table()
    assert fake.metric_calls == calls  # read from the cache
    custom_file.write_text(custom_file.read_text() + "# edited\n")
    pd.testing.assert_frame_equal(table(), first)
    assert fake.metric_calls == calls + 1  # the custom metrics changed: computed again
    core.cache_metrics([folder], [xml], builtin, custom_file, custom, 1)
    final = next(folder.glob("*.LOCATIONS.json"))
    os.utime(final, ns=(final.stat().st_atime_ns, final.stat().st_mtime_ns + 10**9))
    table()
    assert fake.metric_calls == calls + 3  # the simulation output changed: computed again


def test_node_skips_finished_and_reruns_partial(tmp_path, fake, monkeypatch):
    from inverse_design.gui import slurm_chain

    monkeypatch.setattr(slurm_chain, "_sbatch", FakeSbatch())
    spec_path = _with_cluster(make_spec(tmp_path / "run", n_generations=1), total_cpus=2)
    with pytest.raises(FileNotFoundError, match="sbatch slurm_run.sh"):
        slurm_chain.run_node(spec_path, 0, 0)
    assert gui_run.main([str(spec_path), "--slurm-step", "-q"]) == 0
    assert slurm_chain.main(["node", str(spec_path), "--generation", "0", "--node", "1"]) == 0
    assert sorted(i for _, i in fake.simulated) == [2, 4, 6, 8, 10, 12, 14, 16]
    assert slurm_chain.run_node(spec_path, 0, 1) == 0  # all finished: nothing runs
    partial = tmp_path / "run" / "arcade_outputs" / "iter_0" / "inputs" / "input_4"
    (partial / "values.json").unlink()  # a killed job left it unfinished
    (next(partial.glob("*.LOCATIONS.json"))).unlink()
    cache = partial.parent.parent / core.METRICS_CACHE_DIR / "input_4.json"
    assert cache.is_file()
    calls = fake.metric_calls
    assert slurm_chain.run_node(spec_path, 0, 1) == 1
    assert cache.is_file() and fake.metric_calls == calls + 1  # only the rerun is recomputed
    with pytest.raises(ValueError, match="2 nodes"):
        slurm_chain.run_node(spec_path, 0, 2)


def test_slurm_chain_stops_when_simulations_keep_failing(tmp_path, fake, monkeypatch):
    from inverse_design.gui import slurm_chain

    sbatch = FakeSbatch()
    monkeypatch.setattr(slurm_chain, "_sbatch", sbatch)
    monkeypatch.setattr(core, "simulate_particles", lambda *a, **k: None)  # ARCADE fails
    spec_path = make_spec(tmp_path / "run", n_generations=1)
    codes = _run_chain(spec_path, sbatch)
    assert codes == [0] * slurm_chain.MAX_ROUNDS + [1]
    status = (tmp_path / "run" / "arcade_outputs" / "run_status.txt").read_text()
    assert "state: failed" in status and "still missing after 3 rounds" in status


def test_dry_run_report(tmp_path, fake):
    ok, text = gui_run.dry_run_report(load_spec(make_spec(tmp_path / "run")))
    assert "java heap     JVM default (no -Xmx)" in text
    assert ok and "CELL_VOLUME_MU" in text and text.endswith("OK: the setup is runnable.")


def test_dry_run_report_shows_the_heap_once_prefixed(tmp_path, fake):
    spec = load_spec(make_spec(tmp_path / "run"))
    spec.java_xmx = "-Xmx3g"
    _, text = gui_run.dry_run_report(spec)
    assert "java heap     -Xmx3g\n" in text


def test_resume_skips_finished_work_and_is_reproducible(tmp_path, fake):
    spec_path = make_spec(tmp_path / "run")
    first = pd.read_csv(gui_run.run(load_spec(spec_path)))
    n_sims, n_metrics = len(fake.simulated), fake.metric_calls

    second = pd.read_csv(gui_run.run(load_spec(spec_path)))
    assert len(fake.simulated) == n_sims and fake.metric_calls == n_metrics
    pd.testing.assert_frame_equal(first, second)

    # Lose one finished simulation and generation 1's tables: only that one re-runs.
    out_root = tmp_path / "run" / "arcade_outputs"
    (out_root / "iter_1" / "final_metrics.csv").unlink()
    sim = out_root / "iter_1" / "inputs" / "input_5"
    for f in sim.iterdir():
        f.unlink()
    sim.rmdir()
    third = pd.read_csv(gui_run.run(load_spec(spec_path)))
    assert fake.simulated[n_sims:] == [("iter_1", 5)]
    pd.testing.assert_frame_equal(first, third)


def test_partial_simulation_is_pruned_and_rerun(tmp_path, fake):
    spec_path = make_spec(tmp_path / "run", n_generations=1)
    assert gui_run.run(load_spec(spec_path), prepare_only=True).name == "iter_0"
    # A killed job leaves a folder without the last LOCATIONS file.
    partial = tmp_path / "run" / "arcade_outputs" / "iter_0" / "inputs" / "input_3"
    partial.mkdir(parents=True)
    gui_run.run(load_spec(spec_path))
    assert ("iter_0", 3) in fake.simulated and len(fake.simulated) == 16


def test_prepare_only_writes_next_generation_without_simulating(tmp_path, fake):
    run_dir = tmp_path / "run"
    spec_path = make_spec(run_dir, n_particles=20, n_generations=1)
    prepared = gui_run.run(load_spec(spec_path), prepare_only=True)
    assert prepared == run_dir / "arcade_inputs" / "iter_0"
    assert len(list((prepared / "inputs").glob("input_*.xml"))) == 20
    assert not fake.simulated
    assert not (run_dir / "arcade_outputs" / "iter_0" / "final_metrics.csv").exists()

    gui_run.run(load_spec(spec_path))  # simulate generation 0
    assert len(fake.simulated) == 20

    # Extend to two generations: prepare-only lays down iter_1 (with lineage) and stops.
    spec = load_spec(spec_path)
    spec.hyperparameters.n_generations = 2
    prepared = gui_run.run(spec, prepare_only=True)
    assert prepared == run_dir / "arcade_inputs" / "iter_1"
    assert len(list((prepared / "inputs").glob("input_*.xml"))) == 20
    assert (prepared / "lineage.csv").exists()
    assert len(fake.simulated) == 20
    log = pd.read_csv(prepared / "parameter_log.csv")
    for label, (lo, hi) in BOUNDS.items():
        assert log[label].between(lo, hi).all()

    final = gui_run.run(spec)
    assert len(fake.simulated) == 40
    assert set(pd.read_csv(final)["generation"]) == {1}


def test_changed_spec_refuses_to_resume(tmp_path, fake):
    spec_path = make_spec(tmp_path / "run", n_generations=1)
    gui_run.run(load_spec(spec_path))
    spec = load_spec(spec_path)
    spec.parameters[0].max = 4000.0
    with pytest.raises(core.SpecError, match="parameters"):
        gui_run.run(spec)


def test_dry_run_prints_plan_and_writes_nothing(tmp_path, fake, capsys):
    run_dir = tmp_path / "run"
    spec_path = make_spec(run_dir)
    assert gui_run.main(["--dry-run", str(run_dir)]) == 0
    out = capsys.readouterr().out
    assert "CELL_VOLUME_MU" in out and "spread_std" in out and "OK" in out
    assert "iter_1: not started" in out
    assert not (run_dir / "arcade_inputs").exists()
    assert not (run_dir / "arcade_outputs").exists()
    assert not fake.simulated


def test_dry_run_reports_problems(tmp_path, fake, monkeypatch, capsys):
    run_dir = tmp_path / "run"
    spec_path = make_spec(run_dir)
    spec = load_spec(spec_path)
    spec.parameters[1].min = 2.0
    spec.hyperparameters.rf_type = "RF"
    save_spec(spec, spec_path)
    (run_dir / "arcade.jar").unlink()
    monkeypatch.setattr(core, "find_java", lambda: None)
    assert gui_run.main(["--dry-run", str(spec_path)]) == 2
    err = capsys.readouterr().err
    assert "ACCURACY: min" in err
    assert "ARCADE JAR not found" in err
    assert "Java was not found" in err
    assert "rf_type 'RF'" in err


def test_main_runs_and_reports_errors(tmp_path, fake, capsys):
    spec_path = make_spec(tmp_path / "run", n_generations=1)
    assert gui_run.main([str(spec_path), "--n-cpu", "1"]) == 0
    assert "final_particles.csv" in capsys.readouterr().out
    assert gui_run.main([str(tmp_path / "missing.json")]) == 2


def test_all_failed_simulations_give_clear_error(tmp_path, fake, monkeypatch):
    spec_path = make_spec(tmp_path / "run", n_generations=1)
    monkeypatch.setattr(metrics_plugin, "compute_particle_metrics", lambda *a, **k: {})
    with pytest.raises(RuntimeError, match="none of the 16 simulations"):
        gui_run.run(load_spec(spec_path))
    # Nothing was marked as analysed, so a later run retries the metrics.
    assert not (tmp_path / "run" / "arcade_outputs" / "iter_0" / "final_metrics.csv").exists()


def test_non_finite_error_names_the_target(tmp_path, fake, monkeypatch):
    spec_path = make_spec(tmp_path / "run", n_generations=1)
    monkeypatch.setattr(
        metrics_plugin,
        "compute_particle_metrics",
        lambda *a, **k: {"growth": float("inf"), "spread_std": 0.1},
    )
    with pytest.raises(RuntimeError) as err:
        gui_run.run(load_spec(spec_path))
    assert "growth 16/16" in str(err.value)
    assert "spread_std 0/16" in str(err.value)


@pytest.mark.parametrize(
    ("stderr", "major"),
    [
        ('openjdk version "11.0.33.1" 2026-11-17', 11),
        ('openjdk version "17.0.8" 2023-07-18', 17),
        ('java version "1.8.0_392"', 8),
        ('openjdk version "21" 2023-09-19', 21),
        ("something else", None),
    ],
)
def test_java_version_parses_java_dash_version(monkeypatch, stderr, major):
    import subprocess

    result = subprocess.CompletedProcess([], 0, stdout="", stderr=stderr)
    monkeypatch.setattr(core.subprocess, "run", lambda *a, **k: result)
    assert core.java_version("java") == major


def test_java_version_of_missing_executable_is_unknown(tmp_path):
    assert core.java_version(str(tmp_path / "no_java")) is None


def test_java_problem_rejects_java_8_and_accepts_11(monkeypatch):
    monkeypatch.setattr(core, "find_java", lambda: "/opt/java")
    monkeypatch.setattr(core, "java_version", lambda java: 8)
    assert "Java 8" in core.java_problem() and "Java 11 or newer" in core.java_problem()
    monkeypatch.setattr(core, "java_version", lambda java: 11)
    assert core.java_problem() is None
    monkeypatch.setattr(core, "java_version", lambda java: None)  # unknown: do not block
    assert core.java_problem() is None
    monkeypatch.setattr(core, "find_java", lambda: None)
    assert "not found" in core.java_problem()


def test_box_prior_and_metric_requests():
    cols = ["a", "b"]
    ranges = {"a": (0.0, 1.0), "b": (10.0, 20.0)}
    assert core.box_prior_pdf(np.array([0.5, 15.0]), cols, ranges) == 1.0
    assert core.box_prior_pdf(np.array([0.5, 25.0]), cols, ranges) == 0.0
    assert core.box_prior_pdf(np.array([-0.1, 15.0]), cols, ranges) == 0.0
    metrics = [
        MetricSpec("doub_time", "builtin", 1.0),
        MetricSpec("doub_time_std", "builtin", 1.0),
        MetricSpec("diam_std", "custom", 1.0),
    ]
    assert core.metric_requests(metrics) == (["doub_time"], ["diam"])


def test_metric_setup_error_stops_the_run(tmp_path, fake, monkeypatch):
    spec_path = make_spec(tmp_path / "run", n_generations=1)

    def broken(*args, **kwargs):
        raise ValueError("Unknown built-in metric(s) ['growth']")

    monkeypatch.setattr(metrics_plugin, "compute_particle_metrics", broken)
    assert gui_run.main([str(spec_path)]) == 1
    assert not (tmp_path / "run" / "arcade_outputs" / "iter_0" / "final_metrics.csv").exists()


def _status(run_dir: Path) -> dict:
    text = (run_dir / "arcade_outputs" / "run_status.txt").read_text()
    return dict(line.split(": ", 1) for line in text.splitlines())


def test_run_status_records_finished_waiting_and_failed(tmp_path, fake, monkeypatch):
    run_dir = tmp_path / "run"
    spec_path = make_spec(run_dir, n_generations=1)

    gui_run.run(load_spec(spec_path), prepare_only=True)
    status = _status(run_dir)
    assert status["state"] == "waiting"
    assert "iter_0: inputs prepared, 16 simulations pending" in status["detail"]
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d", status["updated"])

    gui_run.run(load_spec(spec_path))
    status = _status(run_dir)
    assert status["state"] == "finished"
    assert "final_particles.csv" in status["detail"]

    spec = load_spec(spec_path)
    spec.parameters[0].max = 4000.0
    with pytest.raises(core.SpecError):
        gui_run.run(spec)
    status = _status(run_dir)
    assert status["state"] == "failed"
    assert "cannot be run" in status["detail"] and "\n" not in status["detail"]


def test_run_status_records_runtime_failure(tmp_path, fake, monkeypatch):
    run_dir = tmp_path / "run"
    spec_path = make_spec(run_dir, n_generations=1)
    monkeypatch.setattr(metrics_plugin, "compute_particle_metrics", lambda *a, **k: {})
    with pytest.raises(RuntimeError):
        gui_run.run(load_spec(spec_path))
    status = _status(run_dir)
    assert status["state"] == "failed"
    assert status["detail"].startswith("RuntimeError: iter_0: none of the 16 simulations")


def test_sigterm_records_stopped_and_main_exits_143(tmp_path, fake, monkeypatch, capsys):
    import signal

    run_dir = tmp_path / "run"
    spec_path = make_spec(run_dir, n_generations=1)
    previous = signal.getsignal(signal.SIGTERM)

    def killed(*args, **kwargs):
        signal.raise_signal(signal.SIGTERM)

    monkeypatch.setattr(core, "simulate_particles", killed)
    try:
        assert gui_run.main([str(spec_path)]) == 143
    finally:
        signal.signal(signal.SIGTERM, previous)
    assert "re-run the same command to resume" in capsys.readouterr().err
    status = _status(run_dir)
    assert status["state"] == "stopped"
    assert "SIGTERM" in status["detail"]
