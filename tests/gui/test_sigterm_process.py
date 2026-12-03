"""SIGTERM handling of an exported run directory, end to end in real processes.

Slurm (at a time limit or scancel) signals only the job's top process, then SIGKILLs the
rest. The exported scripts exec down to the runner, which must record ``stopped``, stop
its simulation workers and their ARCADE processes, and exit with 143.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from inverse_design.gui import export
from inverse_design.gui.spec import Hyperparameters, MetricSpec, ParameterSpec, SimulationSettings

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="POSIX signals and bash")

SAMPLE = (
    Path(__file__).resolve().parents[2] / "src/inverse_design/sample_inputs/sample_combined_v3.xml"
)

# Stands in for ARCADE: records its pid, then runs until killed.
FAKE_JAVA = """#!/usr/bin/env bash
if [ "$1" = "-version" ]; then echo 'openjdk version "17.0.8"' >&2; exit 0; fi
echo $$ > "$FAKE_JAVA_DIR/java_$$.pid"
exec sleep 300
"""


def _status(run_dir: Path) -> dict[str, str]:
    path = run_dir / "arcade_outputs" / "run_status.txt"
    if not path.exists():
        return {}
    return dict(line.split(": ", 1) for line in path.read_text().splitlines() if ": " in line)


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def _wait_for(condition, timeout: float) -> bool:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if condition():
            return True
        time.sleep(0.1)
    return False


def test_sigterm_to_top_process_stops_run_and_arcade(tmp_path):
    jar = tmp_path / "arcade.jar"
    jar.write_bytes(b"")
    spec = export.build_spec(
        template_path=SAMPLE,
        jar_path=jar,
        simulation=SimulationSettings(seeds=1, ticks=2880, interval=720, radius=8, margin=2),
        parameters=[
            ParameterSpec("population:cancerous:ACCURACY", "ACCURACY", 0.8, 0.4, 1.0),
        ],
        metrics=[MetricSpec("n_cells", "builtin", 100.0)],
        hyperparameters=Hyperparameters(n_particles=4, n_generations=1, n_cpu=2),
    )
    run_dir = tmp_path / "run"
    export.export_run(spec, run_dir, SAMPLE)

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "java").write_text(FAKE_JAVA)
    (bin_dir / "java").chmod(0o755)
    pid_dir = tmp_path / "pids"
    pid_dir.mkdir()
    env = {
        **os.environ,
        "PATH": os.pathsep.join(
            [str(bin_dir), str(Path(sys.executable).parent), os.environ["PATH"]]
        ),
        "FAKE_JAVA_DIR": str(pid_dir),
    }

    proc = subprocess.Popen(
        ["bash", str(run_dir / "run.sh")],
        cwd=run_dir,
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        start_new_session=True,
    )
    try:
        # Two workers (n_cpu = 2), each running one fake ARCADE.
        assert _wait_for(lambda: len(list(pid_dir.glob("java_*.pid"))) == 2, 60), (
            proc.stderr.read().decode() if proc.poll() is not None else "simulations did not start"
        )
        java_pids = [int(p.read_text()) for p in pid_dir.glob("java_*.pid")]

        os.kill(proc.pid, signal.SIGTERM)  # the top process only, as Slurm does

        assert proc.wait(timeout=8) == 143
        assert "re-run the same command to resume" in proc.stderr.read().decode()
        status = _status(run_dir)
        assert status["state"] == "stopped"
        assert "SIGTERM" in status["detail"]
        assert _wait_for(lambda: not any(_alive(p) for p in java_pids), 5)
        # The pending simulations were cancelled, not started.
        assert len(list(pid_dir.glob("java_*.pid"))) == 2
    finally:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait()
