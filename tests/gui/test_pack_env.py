"""``python -m inverse_design.gui.pack_env`` and the Slurm scripts' fast start.

On a cluster file system such as Hyak's GPFS, importing scikit-learn, scipy and pandas
from the environment takes minutes per job; from node-local disk it takes seconds.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from inverse_design.gui import export, pack_env
from tests.gui.test_export import SAMPLE, _fake_bin, _spec

pytestmark = pytest.mark.skipif(
    not (shutil.which("zstd") and shutil.which("tar") and shutil.which("flock")),
    reason="needs zstd, tar and flock",
)


def _fake_env(root: Path, name: str = "ded_env") -> Path:
    """An environment whose ``python`` reports where it runs from."""
    env = root / name
    (env / "bin").mkdir(parents=True)
    python = env / "bin" / "python"
    python.write_text('#!/usr/bin/env bash\necho "python=$0 $*"\n')
    python.chmod(0o755)
    site = env / "lib" / "python3.11" / "site-packages"
    (site / "numpy-2.0.dist-info").mkdir(parents=True)
    (site / "numpy").mkdir()
    (site / "numpy" / "__init__.py").write_text("")
    (env / "conda-meta").mkdir()
    (env / "conda-meta" / "python-3.11.json").write_text("{}")
    return env


def test_pack_writes_archive_and_fingerprint(tmp_path):
    env = _fake_env(tmp_path)
    assert pack_env.main(["--env", str(env)]) == 0
    archive = Path(str(env) + pack_env.ARCHIVE_SUFFIX)
    assert archive.is_file()
    meta = json.loads(Path(str(archive) + ".json").read_text())
    assert meta["fingerprint"] == pack_env.fingerprint(env)

    out = tmp_path / "unpacked"
    out.mkdir()
    subprocess.run(
        f"zstd -d -q -c '{archive}' | tar -xf - -C '{out}' --strip-components=1",
        shell=True,
        check=True,
    )
    assert (out / "bin" / "python").stat().st_mode & 0o111
    assert (out / "lib/python3.11/site-packages/numpy/__init__.py").is_file()
    assert pack_env.status(env) == "current"


def test_status_sees_a_changed_environment(tmp_path):
    env = _fake_env(tmp_path)
    assert pack_env.status(env) == "none"
    assert pack_env.main(["--env", str(env)]) == 0
    site = env / "lib" / "python3.11" / "site-packages"
    (site / "scipy-1.14.dist-info").mkdir()  # pip install scipy after packing
    assert pack_env.status(env) == "stale"
    assert pack_env.main(["--env", str(env)]) == 0
    assert pack_env.status(env) == "current"


def test_pack_refuses_a_missing_environment(tmp_path, capsys):
    assert pack_env.main(["--env", str(tmp_path / "nope")]) == 2
    assert "not a directory" in capsys.readouterr().err


def _run_node_script(tmp_path: Path, env_dir: Path, extra: dict | None = None):
    run_dir = tmp_path / "run"
    if not run_dir.exists():
        export.export_run(_spec(), run_dir, SAMPLE)
    bin_dir = tmp_path / "bin"
    _fake_bin(bin_dir)  # the GPFS python: on PATH before the unpacked copy is added
    env = {
        **os.environ,
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "CONDA_PREFIX": str(env_dir),
        "TMPDIR": str(tmp_path / "node_tmp"),
        "SLURM_ARRAY_TASK_ID": "0",
        "SLURM_CPUS_PER_TASK": "2",
        **(extra or {}),
    }
    env.pop("VIRTUAL_ENV", None)
    return subprocess.run(
        ["bash", str(run_dir / export.SLURM_ARRAY_FILENAME), "1"],
        capture_output=True,
        text=True,
        cwd=run_dir,
        env=env,
    )


def test_node_job_runs_python_from_the_unpacked_copy(tmp_path):
    env_dir = _fake_env(tmp_path / "gscratch")
    assert pack_env.main(["--env", str(env_dir)]) == 0
    res = _run_node_script(tmp_path, env_dir)
    assert res.returncode == 0, res.stderr
    local = tmp_path / "node_tmp"
    assert f"python={local}/" in res.stdout  # the node-local copy ran
    assert "slurm_chain node" in res.stdout
    # A second job on the same node reuses the copy instead of unpacking again.
    copies = [p for p in (local).rglob("bin/python")]
    assert len(copies) == 1
    marker = copies[0].parent.parent / "reused"
    marker.write_text("")
    res = _run_node_script(tmp_path, env_dir)
    assert res.returncode == 0, res.stderr
    assert marker.exists()


def test_node_job_without_archive_uses_the_environment_as_is(tmp_path):
    env_dir = _fake_env(tmp_path / "gscratch")
    res = _run_node_script(tmp_path, env_dir)
    assert res.returncode == 0, res.stderr
    assert "python=" not in res.stdout  # the fake GPFS python on PATH echoes only its args
    assert "slurm_chain node" in res.stdout
    assert not (tmp_path / "node_tmp").exists()


def test_broken_archive_falls_back_with_a_warning(tmp_path):
    env_dir = _fake_env(tmp_path / "gscratch")
    Path(str(env_dir) + pack_env.ARCHIVE_SUFFIX).write_bytes(b"not zstd")
    res = _run_node_script(tmp_path, env_dir)
    assert res.returncode == 0, res.stderr
    assert "could not unpack" in res.stderr
    assert "slurm_chain node" in res.stdout


def test_dry_run_reports_the_packed_environment(tmp_path, monkeypatch):
    from inverse_design.gui import run

    env = _fake_env(tmp_path)
    monkeypatch.setenv("CONDA_PREFIX", str(env))
    monkeypatch.delenv("VIRTUAL_ENV", raising=False)
    monkeypatch.setattr(shutil, "which", lambda name, *a, **k: f"/usr/bin/{name}")
    line, problem = run._packed_env_report()
    assert "pack_env" in line and "Tip" in line and problem is None

    assert pack_env.main(["--env", str(env)]) == 0
    line, problem = run._packed_env_report()
    assert "packed" in line and problem is None

    (env / "lib/python3.11/site-packages/scipy-1.14.dist-info").mkdir()
    line, problem = run._packed_env_report()
    assert line == "" and "older than" in problem and "pack_env" in problem
