"""Export of a GUI run directory (pure Python, no Qt)."""

from __future__ import annotations

import json

import os
from dataclasses import replace
from pathlib import Path

import pytest

from inverse_design.gui import export, xml_template
from inverse_design.gui.spec import (
    CUSTOM_METRICS_FILENAME,
    SPEC_FILENAME,
    TEMPLATE_FILENAME,
    Hyperparameters,
    MetricSpec,
    ParameterSpec,
    ClusterSettings,
    RunPaths,
    SimulationSettings,
    load_spec,
)

SAMPLE = (
    Path(__file__).resolve().parents[2] / "src/inverse_design/sample_inputs/sample_combined_v3.xml"
)
SIM = SimulationSettings(seeds=3, ticks=2880, interval=720, radius=8, margin=2, seed_start=0)


def _stubbed(func) -> bool:
    try:
        func()
    except NotImplementedError:
        return True
    except Exception:
        return False
    return False


@pytest.fixture
def template_writer(monkeypatch, tmp_path):
    """Use the real write_template_copy; fall back to a fake while it is a stub."""
    probe = tmp_path / "probe.xml"
    if _stubbed(lambda: xml_template.write_template_copy(SAMPLE, probe, SIM)):

        def fake(src: Path, out: Path, sim: SimulationSettings) -> None:
            Path(out).write_text(Path(src).read_text() + f"<!-- ticks={sim.ticks} -->\n")

        monkeypatch.setattr(xml_template, "write_template_copy", fake)
    probe.unlink(missing_ok=True)


def _spec(custom: Path | None = None, **kwargs):
    metrics = [MetricSpec("n_cells", "builtin", 100.0)]
    if custom is not None:
        metrics.append(MetricSpec("final_diameter_mm", "custom", 1.5))
    return export.build_spec(
        template_path=SAMPLE,
        jar_path=kwargs.pop("jar_path", "/opt/arcade/arcade.jar"),
        simulation=SIM,
        parameters=[
            ParameterSpec(
                "population:cancerous:CELL_VOLUME.MU", "CELL_VOLUME_MU", 2250.0, 1125.0, 3375.0
            )
        ],
        metrics=metrics,
        hyperparameters=Hyperparameters(n_particles=16, n_generations=2),
        paths=RunPaths("in", "out"),
        custom_metrics_file=custom,
        analysis_code=kwargs.pop("analysis_code", ()),
    )


def _custom_file(tmp_path: Path) -> Path:
    path = tmp_path / "src" / "my_metrics.py"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("def final_diameter_mm(seed):\n    return 1.0\n")
    return path


def test_build_spec_keeps_source_paths():
    spec = _spec()
    assert spec.template_path == str(SAMPLE)
    assert spec.custom_metrics_file is None
    assert spec.validate() == []


def test_export_round_trip(tmp_path, template_writer):
    custom = _custom_file(tmp_path)
    spec = _spec(custom)
    run_dir = tmp_path / "run"
    spec_path = export.export_run(spec, run_dir, SAMPLE, custom)

    assert spec_path == (run_dir / SPEC_FILENAME).resolve()
    for name in (TEMPLATE_FILENAME, CUSTOM_METRICS_FILENAME, "run.sh", "README.txt"):
        assert (run_dir / name).is_file(), name
    assert (run_dir / CUSTOM_METRICS_FILENAME).read_text() == custom.read_text()

    loaded = export.load_run(spec_path)
    assert loaded.template_path == TEMPLATE_FILENAME
    assert loaded.custom_metrics_file == CUSTOM_METRICS_FILENAME
    assert loaded.resolve(loaded.template_path) == (run_dir / TEMPLATE_FILENAME).resolve()
    custom_copy = (run_dir / CUSTOM_METRICS_FILENAME).resolve()
    assert loaded.resolve(loaded.custom_metrics_file) == custom_copy
    assert loaded.parameters == spec.parameters
    assert loaded.metrics == spec.metrics
    assert loaded.hyperparameters == spec.hyperparameters
    assert loaded.simulation == spec.simulation
    assert loaded.paths == RunPaths("in", "out")


def test_run_script_and_readme(tmp_path, template_writer):
    run_dir = tmp_path / "run"
    export.export_run(_spec(), run_dir, SAMPLE)
    script = run_dir / "run.sh"
    assert os.access(script, os.X_OK)
    assert "\nexec python -m inverse_design.gui.run " in script.read_text()
    readme = (run_dir / "README.txt").read_text()
    # README.txt travels to the cluster, so it must not hold this computer's paths.
    assert str(tmp_path) not in readme
    assert "bash run.sh --dry-run" in readme
    assert "final_candidates.csv" in readme
    assert "random-forest weights" in readme
    assert "not a calibrated posterior" in readme
    assert not (run_dir / CUSTOM_METRICS_FILENAME).exists()
    assert "slurm_array.sh" in readme and "final_summary.png" in readme
    assert "--prepare-only" in readme


def test_slurm_array_script(tmp_path, template_writer):
    import subprocess

    run_dir = tmp_path / "run"
    export.export_run(_spec(), run_dir, SAMPLE)
    script = run_dir / export.SLURM_ARRAY_FILENAME
    assert os.access(script, os.X_OK)
    text = script.read_text()
    assert "python -m inverse_design.gui.run_one" in text
    assert '--index "$((SLURM_ARRAY_TASK_ID + OFFSET))"' in text
    assert "#SBATCH --output=slurm_logs/" in text and (run_dir / "slurm_logs").is_dir()
    assert subprocess.run(["bash", "-n", str(script)]).returncode == 0
    # Outside Slurm it refuses to run instead of simulating something arbitrary.
    res = subprocess.run(["bash", str(script), "0"], capture_output=True, text=True, cwd=run_dir)
    assert res.returncode != 0 and "sbatch --array" in res.stderr


def test_array_ranges_and_command():
    assert export.array_ranges([1, 2, 3, 7, 9, 10]) == "1-3,7,9-10"
    assert export.array_ranges([5, 5, 4]) == "4-5"
    assert export.array_ranges([]) == ""
    cmds = export.slurm_array_commands(Path("/a b/run"), 2, [1, 2])
    assert cmds == ['sbatch --array=1-2 --chdir="/a b/run" "/a b/run/slurm_array.sh" 2']
    assert export.slurm_array_commands(Path("/r"), 0, []) == []


def test_array_commands_split_at_max_array_size():
    head = "sbatch --array={} --chdir=/r /r/slurm_array.sh 3"
    # Every index below the limit: one line, no offset.
    assert export.slurm_array_commands(Path("/r"), 3, range(1, 1001), 1001) == [
        head.format("1-1000")
    ]
    # Task ids must stay below MaxArraySize, so 1001-1024 run as ids 0-23 with offset 1001.
    assert export.slurm_array_commands(Path("/r"), 3, range(1, 1025), 1001) == [
        head.format("1-1000"),
        head.format("0-23") + " 1001",
    ]
    assert export.slurm_array_commands(Path("/r"), 3, [5, 250, 260], 100) == [
        head.format("5"),
        head.format("50,60") + " 200",
    ]


def test_slurm_max_array_size(monkeypatch):
    import subprocess

    monkeypatch.setattr(export.shutil, "which", lambda name: None)
    assert export.slurm_max_array_size() is None

    config = "MailProg = /bin/mail\nMaxArraySize            = 40001\nMaxJobCount = 10000\n"
    monkeypatch.setattr(export.shutil, "which", lambda name: "/usr/bin/scontrol")
    monkeypatch.setattr(
        export.subprocess,
        "run",
        lambda *a, **k: subprocess.CompletedProcess(a, 0, stdout=config, stderr=""),
    )
    assert export.slurm_max_array_size() == 40001

    def fail(*a, **k):
        raise subprocess.CalledProcessError(1, "scontrol")

    monkeypatch.setattr(export.subprocess, "run", fail)
    assert export.slurm_max_array_size() is None


def _fake_bin(bin_dir: Path) -> None:
    """``python`` echoes its arguments; ``java`` exists (the scripts check both)."""
    bin_dir.mkdir(exist_ok=True)
    for name in ("python", "java"):
        fake = bin_dir / name
        fake.write_text('#!/usr/bin/env bash\necho "$@"\n')
        fake.chmod(0o755)


def test_slurm_array_script_adds_offset(tmp_path, template_writer):
    import subprocess

    run_dir = tmp_path / "run"
    export.export_run(_spec(), run_dir, SAMPLE)
    bin_dir = tmp_path / "bin"
    _fake_bin(bin_dir)
    env = {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}", "SLURM_ARRAY_TASK_ID": "3"}
    script = str(run_dir / export.SLURM_ARRAY_FILENAME)
    res = subprocess.run(
        ["bash", script, "2", "1001"], capture_output=True, text=True, cwd=run_dir, env=env
    )
    assert res.returncode == 0 and "--generation 2 --index 1004" in res.stdout
    res = subprocess.run(
        ["bash", script, "2"], capture_output=True, text=True, cwd=run_dir, env=env
    )
    assert res.returncode == 0 and "--index 3" in res.stdout


def test_template_gets_simulation_settings(tmp_path):
    if _stubbed(lambda: xml_template.read_simulation_settings(SAMPLE)):
        pytest.skip("xml_template is still a stub")
    run_dir = tmp_path / "run"
    export.export_run(_spec(), run_dir, SAMPLE)
    sim = xml_template.read_simulation_settings(run_dir / TEMPLATE_FILENAME)
    assert (sim.seeds, sim.ticks, sim.interval, sim.radius) == (3, 2880, 720, 8)


def test_relative_jar_becomes_absolute(tmp_path, template_writer, monkeypatch):
    monkeypatch.chdir(tmp_path)
    spec_path = export.export_run(_spec(jar_path="arcade.jar"), tmp_path / "run", SAMPLE)
    assert export.load_run(spec_path).jar_path == str((tmp_path / "arcade.jar").resolve())


def test_refuses_different_spec_unless_overwrite(tmp_path, template_writer):
    run_dir = tmp_path / "run"
    export.export_run(_spec(), run_dir, SAMPLE)
    export.export_run(_spec(), run_dir, SAMPLE)  # identical spec: allowed
    changed = replace(_spec(), hyperparameters=Hyperparameters(n_particles=32))
    with pytest.raises(export.RunDirConflict):
        export.export_run(changed, run_dir, SAMPLE)
    export.export_run(changed, run_dir, SAMPLE, overwrite=True)
    assert export.load_run(run_dir / SPEC_FILENAME).hyperparameters.n_particles == 32


def test_reexport_loaded_run_in_place(tmp_path, template_writer):
    custom = _custom_file(tmp_path)
    run_dir = tmp_path / "run"
    spec_path = export.export_run(_spec(custom), run_dir, SAMPLE, custom)
    loaded = export.load_run(spec_path)
    template = loaded.resolve(loaded.template_path)
    copy = loaded.resolve(loaded.custom_metrics_file)
    before = template.read_text()
    export.export_run(loaded, run_dir, template, copy)
    assert template.read_text().strip()
    assert copy.read_text() == custom.read_text()
    if not _stubbed(lambda: xml_template.read_simulation_settings(SAMPLE)):
        assert template.read_text() == before


def test_invalid_spec_and_missing_files(tmp_path, template_writer):
    bad = replace(_spec(), metrics=[])
    with pytest.raises(export.ExportError, match="target metric"):
        export.export_run(bad, tmp_path / "a", SAMPLE)
    with pytest.raises(export.ExportError, match="Template not found"):
        export.export_run(_spec(), tmp_path / "b", tmp_path / "missing.xml")
    custom_spec = _spec(tmp_path / "nope.py")
    with pytest.raises(export.ExportError, match="no custom metrics file"):
        export.export_run(custom_spec, tmp_path / "c", SAMPLE, None)
    with pytest.raises(export.ExportError, match="not found"):
        export.export_run(custom_spec, tmp_path / "d", SAMPLE, tmp_path / "nope.py")
    assert not (tmp_path / "a").exists()


def test_run_command_quotes_spaces():
    assert export.run_command(Path("/r")) == "bash /r/run.sh"
    assert export.run_command(Path("/my runs/x")) == 'bash "/my runs/x/run.sh"'


def test_copy_jar_makes_run_dir_portable(tmp_path, template_writer):
    jar = tmp_path / "src" / "arcade-x.jar"
    jar.parent.mkdir()
    jar.write_bytes(b"jar")
    run_dir = tmp_path / "run"
    spec_path = export.export_run(_spec(jar_path=str(jar)), run_dir, SAMPLE, copy_jar=True)
    assert (run_dir / "arcade-x.jar").read_bytes() == b"jar"
    moved = tmp_path / "elsewhere"
    run_dir.rename(moved)  # as after rsync to a cluster
    loaded = load_spec(moved / SPEC_FILENAME)
    assert loaded.jar_path == "arcade-x.jar"
    assert loaded.resolve(loaded.jar_path) == (moved / "arcade-x.jar").resolve()
    # re-exporting the loaded run in place: source JAR == destination
    export.export_run(loaded, moved, moved / TEMPLATE_FILENAME, copy_jar=True)
    assert (moved / "arcade-x.jar").read_bytes() == b"jar"
    assert "copy of the ARCADE JAR" in (moved / export.README_FILENAME).read_text()


def test_copy_jar_needs_an_existing_jar(tmp_path, template_writer):
    with pytest.raises(export.ExportError, match="Cannot copy the ARCADE JAR"):
        export.export_run(
            _spec(jar_path=str(tmp_path / "no.jar")), tmp_path / "r", SAMPLE, copy_jar=True
        )
    assert not (tmp_path / "r").exists()


def test_cluster_settings_fill_the_slurm_files(tmp_path, template_writer):
    cluster = ClusterSettings(
        account="cheme",
        partition="compute",
        env_setup="module load coenv/jdk/17.0.8\nsource /g/ded_env/bin/activate",
        job_time="2-00:00:00",
        task_time="01:00:00",
        mem_per_cpu="8G",
    )
    run_dir = tmp_path / "run"
    export.export_run(replace(_spec(), cluster=cluster), run_dir, SAMPLE)
    run_text = (run_dir / export.SLURM_RUN_FILENAME).read_text()
    array_text = (run_dir / export.SLURM_ARRAY_FILENAME).read_text()
    for text in (run_text, array_text):
        assert "#SBATCH --account=cheme\n" in text and "#SBATCH --partition=compute\n" in text
        assert "#SBATCH --mem-per-cpu=8G\n" in text and "source ./env.sh" in text
    assert "#SBATCH --time=2-00:00:00\n" in run_text and "--cpus-per-task=8\n" in run_text
    assert "#SBATCH --time=01:00:00\n" in array_text
    # Slurm sends SIGTERM to the batch script only: each layer execs, so it reaches Python.
    assert "\nexec bash ./run.sh " in run_text
    env_text = (run_dir / export.ENV_FILENAME).read_text()
    assert env_text.endswith("module load coenv/jdk/17.0.8\nsource /g/ded_env/bin/activate\n")
    assert load_spec(run_dir / SPEC_FILENAME).cluster == cluster


def test_empty_cluster_settings_leave_placeholders(tmp_path, template_writer):
    run_dir = tmp_path / "run"
    export.export_run(_spec(), run_dir, SAMPLE)
    text = (run_dir / export.SLURM_RUN_FILENAME).read_text()
    assert "##SBATCH --account=<account>" in text and "#SBATCH --account=" not in text.replace(
        "##SBATCH", ""
    )
    env_lines = (run_dir / export.ENV_FILENAME).read_text().splitlines()
    # Only comments, plus a reminder that env.sh still loads nothing.
    code = [line for line in env_lines if not line.startswith("#")]
    assert len(code) == 1 and code[0].startswith("echo ") and "edit it" in code[0]


def test_cluster_settings_reject_injected_lines(tmp_path, template_writer):
    bad = replace(_spec(), cluster=ClusterSettings(partition="compute\n#SBATCH --x"))
    with pytest.raises(export.ExportError, match="one word"):
        export.export_run(bad, tmp_path / "r", SAMPLE)
    assert "must not be empty" in " ".join(ClusterSettings(task_time="").problems())


def test_spec_without_cluster_block_loads_defaults(tmp_path, template_writer):
    import json

    spec_path = export.export_run(_spec(), tmp_path / "run", SAMPLE)
    data = json.loads(spec_path.read_text())
    del data["cluster"]
    spec_path.write_text(json.dumps(data))
    assert load_spec(spec_path).cluster == ClusterSettings()


def test_slurm_run_script_runs_run_sh(tmp_path, template_writer):
    import subprocess

    run_dir = tmp_path / "run"
    export.export_run(_spec(), run_dir, SAMPLE)
    _fake_bin(tmp_path / "bin")
    env = {**os.environ, "PATH": f"{tmp_path / 'bin'}:{os.environ['PATH']}"}
    script = str(run_dir / export.SLURM_RUN_FILENAME)
    res = subprocess.run(
        ["bash", script],
        capture_output=True,
        text=True,
        cwd=run_dir,
        env={**env, "SLURM_CPUS_PER_TASK": "3"},
    )
    assert res.returncode == 0, res.stderr
    assert res.stdout.strip().endswith("run_spec.json --n-cpu 3")
    res = subprocess.run(["bash", script], capture_output=True, text=True, cwd=tmp_path, env=env)
    assert res.returncode == 2 and "Submit from the run directory" in res.stderr


def _analysis_code(tmp_path: Path) -> tuple[Path, Path]:
    module = tmp_path / "lab" / "lab_tools.py"
    package = tmp_path / "lab" / "lab_pkg"
    package.mkdir(parents=True)
    module.write_text("def count(path):\n    return 1.0\n")
    (package / "__init__.py").write_text("X = 1\n")
    (package / "__pycache__").mkdir()
    (package / "__pycache__" / "junk.pyc").write_bytes(b"0")
    return module, package


def test_export_copies_analysis_code(tmp_path, template_writer):
    custom = _custom_file(tmp_path)
    module, package = _analysis_code(tmp_path)
    spec = _spec(custom, analysis_code=[module, package])
    assert spec.validate() == []
    run_dir = tmp_path / "run"
    spec_path = export.export_run(spec, run_dir, SAMPLE, custom)

    assert (run_dir / "lab_tools.py").read_text() == module.read_text()
    assert (run_dir / "lab_pkg" / "__init__.py").read_text() == "X = 1\n"
    assert not (run_dir / "lab_pkg" / "__pycache__").exists()
    loaded = export.load_run(spec_path)
    assert loaded.analysis_code == ["lab_tools.py", "lab_pkg"]
    assert loaded.resolve("lab_pkg") == (run_dir / "lab_pkg").resolve()
    readme = (run_dir / "README.txt").read_text()
    assert "lab_tools.py" in readme and "lab_pkg" in readme

    # Re-exporting the loaded run in place keeps the copies.
    export.export_run(
        loaded, run_dir, run_dir / TEMPLATE_FILENAME, run_dir / CUSTOM_METRICS_FILENAME
    )
    assert (run_dir / "lab_pkg" / "__init__.py").read_text() == "X = 1\n"


def test_analysis_code_problems(tmp_path, template_writer):
    custom = _custom_file(tmp_path)
    module, _ = _analysis_code(tmp_path)
    assert _spec(None, analysis_code=[module]).validate() == [
        "Analysis code is set but no custom metrics file uses it."
    ]
    twin = tmp_path / "other" / "lab_tools.py"
    twin.parent.mkdir()
    twin.write_text("")
    assert any(
        "different file or folder names" in p
        for p in _spec(custom, analysis_code=[module, twin]).validate()
    )

    run_dir = tmp_path / "run"
    with pytest.raises(export.ExportError, match="not found"):
        export.export_run(
            _spec(custom, analysis_code=[tmp_path / "missing.py"]), run_dir, SAMPLE, custom
        )
    data = tmp_path / "table.csv"
    data.write_text("a\n")
    with pytest.raises(export.ExportError, match=".py file or a folder"):
        export.export_run(_spec(custom, analysis_code=[data]), run_dir, SAMPLE, custom)
    clash = tmp_path / "clash" / "in"  # the run's input subfolder is called "in"
    clash.mkdir(parents=True)
    with pytest.raises(export.ExportError, match="overwrite"):
        export.export_run(_spec(custom, analysis_code=[clash]), run_dir, SAMPLE, custom)


def test_spec_without_analysis_code_loads_empty(tmp_path, template_writer):
    spec_path = export.export_run(_spec(), tmp_path / "run", SAMPLE)
    data = json.loads(spec_path.read_text())
    data.pop("analysis_code")
    spec_path.write_text(json.dumps(data))
    assert export.load_run(spec_path).analysis_code == []


def test_run_script_checks_python_before_running(tmp_path, template_writer):
    spec_path = export.export_run(_spec(), tmp_path / "run", SAMPLE)
    run_sh = (spec_path.parent / "run.sh").read_text()
    assert run_sh.index("command -v python") < run_sh.index("exec python")
    assert "sys.version_info < (3, 11)" in run_sh
    assert 'python -c "import inverse_design"' in run_sh
    env_sh = (spec_path.parent / "env.sh").read_text()
    assert "loads no Java or Python yet" in env_sh  # empty env_setup


def test_filled_env_setup_has_no_reminder(tmp_path, template_writer):
    spec = replace(_spec(), cluster=ClusterSettings(env_setup="module load x"))
    spec_path = export.export_run(spec, tmp_path / "run", SAMPLE)
    env_sh = (spec_path.parent / "env.sh").read_text()
    assert "module load x" in env_sh and "loads no Java" not in env_sh
