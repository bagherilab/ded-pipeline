"""Build a :class:`RunSpec` from GUI state and export a self-contained run directory.

Pure Python (no Qt) so it can be tested and scripted. A run directory holds::

    run_dir/
        run_spec.json       # what to run (paths relative to run_dir)
        template.xml        # the ARCADE template with the simulation settings applied
        custom_metrics.py   # copy of the user's custom metrics file (optional)
        <your code>         # copies of the user's own .py files/packages it imports (optional)
        <name>.jar          # copy of the ARCADE JAR (optional; jar_path is then relative)
        run.sh              # python -m inverse_design.gui.run <run_dir>/run_spec.json
        env.sh              # cluster: loads Java and the Python environment
        slurm_run.sh        # cluster mode A: the whole calibration in one Slurm job
        slurm_array.sh      # cluster mode B: one ARCADE simulation per Slurm array task
        slurm_logs/         # where the Slurm scripts write their logs
        README.txt          # what the files are and how to run them
"""

from __future__ import annotations

import os
import re
import shutil
import stat
import subprocess
import tempfile
from dataclasses import replace
from pathlib import Path
from typing import Iterable, Optional

from inverse_design.gui import xml_template
from inverse_design.gui.spec import (
    CUSTOM_METRICS_FILENAME,
    SPEC_FILENAME,
    ClusterSettings,
    TEMPLATE_FILENAME,
    Hyperparameters,
    MetricSpec,
    ParameterSpec,
    RunPaths,
    RunSpec,
    SimulationSettings,
    load_spec,
    save_spec,
)

RUN_SCRIPT_FILENAME = "run.sh"
ENV_FILENAME = "env.sh"
SLURM_RUN_FILENAME = "slurm_run.sh"
SLURM_ARRAY_FILENAME = "slurm_array.sh"
README_FILENAME = "README.txt"
_RESERVED_NAMES = {
    SPEC_FILENAME,
    TEMPLATE_FILENAME,
    CUSTOM_METRICS_FILENAME,
    RUN_SCRIPT_FILENAME,
    ENV_FILENAME,
    SLURM_RUN_FILENAME,
    SLURM_ARRAY_FILENAME,
    README_FILENAME,
}


class ExportError(ValueError):
    """Raised when a run directory cannot be written; message is shown to the user."""


class RunDirConflict(ExportError):
    """``run_dir`` already holds a different run_spec.json (retry with overwrite=True)."""


def run_command(run_dir: Path) -> str:
    """Shell command that runs an exported run directory (needs the Python environment)."""
    text = str(Path(run_dir) / RUN_SCRIPT_FILENAME)
    if any(ch.isspace() for ch in text):
        text = f'"{text}"'
    return f"bash {text}"


def build_spec(
    *,
    template_path: Path | str,
    jar_path: Path | str,
    simulation: SimulationSettings,
    parameters: Iterable[ParameterSpec],
    metrics: Iterable[MetricSpec],
    hyperparameters: Optional[Hyperparameters] = None,
    paths: Optional[RunPaths] = None,
    custom_metrics_file: Optional[Path | str] = None,
    cluster: Optional[ClusterSettings] = None,
    analysis_code: Iterable[Path | str] = (),
) -> RunSpec:
    """Assemble a RunSpec from GUI state (source paths, not yet the run-dir copies)."""
    return RunSpec(
        template_path=str(template_path),
        jar_path=str(jar_path),
        simulation=simulation,
        parameters=list(parameters),
        metrics=list(metrics),
        hyperparameters=hyperparameters or Hyperparameters(),
        paths=paths or RunPaths(),
        custom_metrics_file=str(custom_metrics_file) if custom_metrics_file else None,
        analysis_code=[str(c) for c in analysis_code],
        cluster=cluster or ClusterSettings(),
    )


def _absolute_jar(spec: RunSpec) -> str:
    """``spec.jar_path`` as an absolute path (relative to run_spec.json for a loaded run)."""
    if not spec.jar_path:
        return spec.jar_path
    return str(spec.resolve(spec.jar_path).resolve())


def _check_target(run_dir: Path, new_spec: RunSpec, overwrite: bool) -> None:
    if run_dir.exists() and not run_dir.is_dir():
        raise ExportError(f"{run_dir} exists and is not a directory.")
    existing = run_dir / SPEC_FILENAME
    if overwrite or not existing.exists():
        return
    try:
        old = load_spec(existing)
    except Exception as exc:  # unreadable spec: treat as a different run
        raise RunDirConflict(
            f"{run_dir} already holds an unreadable {SPEC_FILENAME} ({exc}). "
            "Choose another directory or allow overwriting."
        ) from exc
    if old.to_dict() != new_spec.to_dict():
        raise RunDirConflict(
            f"{run_dir} already holds a different {SPEC_FILENAME}. "
            "Choose another directory or allow overwriting."
        )


def _same_file(a: Path, b: Path) -> bool:
    try:
        return a.exists() and b.exists() and os.path.samefile(a, b)
    except OSError:
        return False


def _write_template(source: Path, dest: Path, simulation: SimulationSettings) -> None:
    """Write via a temp file so re-exporting a loaded run (source == dest) is safe."""
    fd, tmp_name = tempfile.mkstemp(suffix=".xml", dir=dest.parent)
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        xml_template.write_template_copy(source, tmp, simulation)
        tmp.chmod(0o644)  # mkstemp creates 0600; the run dir is meant to be shared
        os.replace(tmp, dest)
    finally:
        tmp.unlink(missing_ok=True)


def _copy_analysis_code(src: Path, dest: Path) -> None:
    """Copy one .py file or package folder (skipping caches) unless it is already there."""
    if _same_file(src, dest):
        return
    if src.is_dir():
        if dest.exists() and not dest.is_dir():
            dest.unlink()
        shutil.copytree(
            src,
            dest,
            dirs_exist_ok=True,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".git"),
        )
    else:
        if dest.is_dir():
            shutil.rmtree(dest)
        shutil.copyfile(src, dest)


_FIX_ENV = (
    "Activate the Python environment that has inverse_design installed: on a cluster, "
    f"put its lines in {ENV_FILENAME} (see README.txt) and run 'source {ENV_FILENAME}'; "
    "on this computer, use 'poetry run' or activate the venv."
)
_PYTHON_CHECK = (
    "# Fail early, with the fix, when no suitable Python is active.\n"
    "command -v python >/dev/null || {\n"
    f'    echo "python not found. {_FIX_ENV}" >&2; exit 2; }}\n'
    "python -c 'import sys; sys.exit(sys.version_info < (3, 11))' || {\n"
    f'    echo "$(python -V 2>&1) is too old (3.11 or newer needed). {_FIX_ENV}" >&2; exit 2; }}\n'
    'python -c "import inverse_design" 2>/dev/null || {\n'
    '    echo "inverse_design is not installed in $(command -v python). '
    f'{_FIX_ENV}" >&2; exit 2; }}\n'
)


def _run_script() -> str:
    return (
        "#!/usr/bin/env bash\n"
        "# Run the ARCADE calibration exported by the inverse_design GUI.\n"
        "# Activate the Python environment that has inverse_design installed first\n"
        f"# (on a cluster: source {ENV_FILENAME}).\n"
        "set -euo pipefail\n"
        'HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"\n'
        + _PYTHON_CHECK
        + "# exec: Python replaces this shell, so a SIGTERM sent to it reaches the runner.\n"
        'exec python -m inverse_design.gui.run "$HERE/run_spec.json" "$@"\n'
    )


def _env_script(cluster: ClusterSettings) -> str:
    setup = cluster.env_setup.strip()
    if setup:
        body = setup + "\n"
    else:
        body = (
            "# Not set in the GUI: replace these examples with your cluster's commands.\n"
            "# module load coenv/jdk/17.0.8                (Hyak; use your cluster's modules)\n"
            "# command -v conda >/dev/null || module load conda\n"
            "# conda activate /path/to/ded_env              (or: source /path/to/venv/bin/activate)\n"
            f'echo "{ENV_FILENAME} loads no Java or Python yet: edit it (see README.txt)." >&2\n'
        )
    return (
        "# Cluster environment for this run directory.\n"
        f"# {SLURM_RUN_FILENAME} and {SLURM_ARRAY_FILENAME} source it before calling Python.\n"
        f"# In a login shell, run 'source {ENV_FILENAME}' before 'bash run.sh --dry-run' or\n"
        "# 'bash run.sh --prepare-only'. It must put Java 11 or newer on PATH and activate\n"
        "# the Python environment that has inverse_design installed.\n" + body
    )


def _sbatch_site_lines(cluster: ClusterSettings) -> str:
    lines = ""
    for flag, value in (("account", cluster.account), ("partition", cluster.partition)):
        if value:
            lines += f"#SBATCH --{flag}={value}\n"
        else:
            lines += f"##SBATCH --{flag}=<{flag}>   (set yours and remove one #)\n"
    return lines


_ENV_CHECK = (
    f'[ -f run_spec.json ] || {{ echo "Submit from the run directory (cd into it first)." >&2; '
    "exit 2; }\n"
    f"source ./{ENV_FILENAME}\n"
    "set -euo pipefail\n"
    'command -v java >/dev/null || { echo "java not found: fix env.sh" >&2; exit 2; }\n'
    'command -v python >/dev/null || { echo "python not found: fix env.sh" >&2; exit 2; }\n'
    'python -c "import inverse_design" 2>/dev/null || '
    '{ echo "inverse_design not importable: fix env.sh" >&2; exit 2; }\n'
)


def _slurm_run_script(spec: RunSpec) -> str:
    cluster = spec.cluster
    n_cpu = spec.hyperparameters.n_cpu
    return (
        "#!/usr/bin/env bash\n"
        "# Cluster mode A: the whole calibration (every generation) in ONE Slurm job.\n"
        "#   cd <run dir> && sbatch slurm_run.sh\n"
        "# The job runs n_cpu ARCADE simulations at a time. If it hits the time limit, submit\n"
        "# it again: finished simulations and generations are skipped.\n"
        "#\n"
        "#SBATCH --job-name=ded_run\n"
        f"#SBATCH --cpus-per-task={n_cpu}\n"
        f"#SBATCH --mem-per-cpu={cluster.mem_per_cpu}\n"
        f"#SBATCH --time={cluster.job_time}\n"
        "#SBATCH --output=slurm_logs/%x_%j.out\n"
        + _sbatch_site_lines(cluster)
        + _ENV_CHECK
        + "# exec: at a time limit or scancel Slurm sends SIGTERM to this script's process\n"
        + "# only, so the runner must replace it to record the stop in run_status.txt.\n"
        + f'exec bash ./{RUN_SCRIPT_FILENAME} --n-cpu "${{SLURM_CPUS_PER_TASK:-{n_cpu}}}"\n'
    )


def array_ranges(indices: Iterable[int]) -> str:
    """Slurm ``--array`` list for ``indices``: [1, 2, 3, 7, 9, 10] -> "1-3,7,9-10"."""
    values = sorted(set(int(i) for i in indices))
    parts: list[str] = []
    start = prev = None
    for v in values:
        if start is None:
            start = prev = v
        elif v == prev + 1:
            prev = v
        else:
            parts.append(f"{start}-{prev}" if prev != start else str(start))
            start = prev = v
    if start is not None:
        parts.append(f"{start}-{prev}" if prev != start else str(start))
    return ",".join(parts)


def slurm_max_array_size() -> Optional[int]:
    """The cluster's MaxArraySize from ``scontrol show config``; None off-cluster or on error.

    It is set by the cluster administrators, not by the user: array task ids must stay
    below it.
    """
    scontrol = shutil.which("scontrol")
    if scontrol is None:
        return None
    try:
        out = subprocess.run(
            [scontrol, "show", "config"], capture_output=True, text=True, timeout=30, check=True
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    match = re.search(r"^\s*MaxArraySize\s*=\s*(\d+)", out, re.MULTILINE)
    return int(match.group(1)) if match else None


def slurm_array_commands(
    run_dir: Path,
    generation: int,
    indices: Iterable[int],
    max_array_size: Optional[int] = None,
) -> list[str]:
    """The sbatch lines that simulate ``indices`` of ``generation`` with slurm_array.sh.

    Slurm rejects array task ids >= MaxArraySize. When an index is that large, the
    indices are split into blocks of ``max_array_size`` and each line passes the block's
    offset as the script's second argument (simulated index = task id + offset).
    """
    run_dir = Path(run_dir)
    script = run_dir / SLURM_ARRAY_FILENAME

    def q(path: Path) -> str:
        text = str(path)
        return f'"{text}"' if any(ch.isspace() for ch in text) else text

    values = sorted(set(int(i) for i in indices))
    if not values:
        return []
    head = f"sbatch --array={{}} --chdir={q(run_dir)} {q(script)} {generation}"
    if max_array_size is None or max_array_size < 1 or values[-1] < max_array_size:
        return [head.format(array_ranges(values))]
    blocks: dict[int, list[int]] = {}
    for v in values:
        offset = (v // max_array_size) * max_array_size
        blocks.setdefault(offset, []).append(v - offset)
    return [
        head.format(array_ranges(ids)) + (f" {offset}" if offset else "")
        for offset, ids in sorted(blocks.items())
    ]


def _slurm_array_script(spec: RunSpec) -> str:
    cluster = spec.cluster
    return (
        "#!/usr/bin/env bash\n"
        "# Cluster mode B: one Slurm array task = one ARCADE simulation of one generation.\n"
        "#\n"
        "# Spreads each generation over many nodes. Per generation:\n"
        "#   1. source env.sh && bash run.sh --prepare-only   writes the generation's ARCADE\n"
        "#      inputs and prints the sbatch line(s) for this script\n"
        "#   2. sbatch --array=... --chdir=<run dir> slurm_array.sh <generation> [offset]\n"
        "#   3. when the array has finished, run step 1 again: it computes the metrics and\n"
        "#      random-forest weights, then writes the next generation (or, after the last\n"
        "#      generation, final_particles.csv, final_candidates.csv and final_summary.png).\n"
        "# Slurm rejects array task ids >= the cluster's MaxArraySize (set by the admins;\n"
        "# see: scontrol show config | grep MaxArraySize). run.sh --prepare-only reads it\n"
        "# and, when needed, prints several sbatch lines whose optional second argument\n"
        "# is an index offset: simulated index = SLURM_ARRAY_TASK_ID + offset.\n"
        "#\n"
        "#SBATCH --job-name=ded_arcade\n"
        "#SBATCH --cpus-per-task=1\n"
        f"#SBATCH --mem-per-cpu={cluster.mem_per_cpu}\n"
        f"#SBATCH --time={cluster.task_time}\n"
        "#SBATCH --output=slurm_logs/%x_%A_%a.out\n"
        + _sbatch_site_lines(cluster)
        + _ENV_CHECK
        + ': "${SLURM_ARRAY_TASK_ID:?submit with: sbatch --array=<list> --chdir=<run dir> '
        'slurm_array.sh <generation> [offset]}"\n'
        'GENERATION="${1:?usage: sbatch --array=<list> --chdir=<run dir> '
        'slurm_array.sh <generation> [offset]}"\n'
        'OFFSET="${2:-0}"\n'
        'python -m inverse_design.gui.run_one "$PWD/run_spec.json" \\\n'
        '    --generation "$GENERATION" --index "$((SLURM_ARRAY_TASK_ID + OFFSET))"\n'
    )


def _readme(spec: RunSpec) -> str:
    hp = spec.hyperparameters
    sim = spec.simulation
    custom = (
        f"  {CUSTOM_METRICS_FILENAME:<18} copy of your custom metric functions\n"
        if spec.custom_metrics_file
        else ""
    )
    custom += "".join(
        f"  {name:<18} copy of your analysis code (imported by {CUSTOM_METRICS_FILENAME})\n"
        for name in spec.analysis_code
    )
    jar_relative = spec.jar_path and not Path(spec.jar_path).is_absolute()
    jar_line = (
        f"  {spec.jar_path:<18} copy of the ARCADE JAR (jar_path in run_spec.json points here)\n"
        if jar_relative
        else ""
    )
    jar_note = (
        ""
        if jar_relative
        else (
            f"  jar_path in run_spec.json is {spec.jar_path}\n"
            "  If the JAR lives elsewhere on the cluster, edit jar_path there (or re-export\n"
            "  with 'Copy the ARCADE JAR into the run directory' ticked).\n"
        )
    )
    return (
        "ARCADE calibration run directory (exported by the inverse_design GUI)\n"
        "=====================================================================\n\n"
        "Files\n"
        f"  {SPEC_FILENAME:<18} run specification: parameters and uniform priors, target\n"
        f"  {'':<18} metrics, hyperparameters, paths (relative to this folder)\n"
        f"  {TEMPLATE_FILENAME:<18} ARCADE XML template with the simulation settings applied\n"
        f"{custom}{jar_line}"
        f"  {RUN_SCRIPT_FILENAME:<18} the DED driver: runs every generation (resumes)\n"
        f"  {ENV_FILENAME:<18} cluster: loads Java and the Python environment\n"
        f"  {SLURM_RUN_FILENAME:<18} cluster mode A: the whole calibration in one Slurm job\n"
        f"  {SLURM_ARRAY_FILENAME:<18} cluster mode B: one ARCADE simulation per array task\n\n"
        "Run on this computer (from inside this folder, with the Python environment that\n"
        "has inverse_design installed activated)\n"
        f"  bash {RUN_SCRIPT_FILENAME} --dry-run    check the setup and print the plan\n"
        f"  bash {RUN_SCRIPT_FILENAME}              run every generation (re-running resumes)\n"
        "  With Poetry instead of an activated environment:\n"
        f'  poetry -C <repository> run bash "$PWD/{RUN_SCRIPT_FILENAME}" --dry-run\n\n'
        "Each generation run.sh writes the ARCADE inputs, runs ARCADE, computes the target\n"
        "metrics, weights the particles with a random forest and perturbs them into the\n"
        "next generation. Re-running it skips finished simulations and generations.\n"
        "ARCADE needs Java 11 or newer on PATH (the paper's runs used Java 17).\n\n"
        "Run on a Slurm cluster (docs/cluster.md in the repository has every command)\n"
        "  1. Copy this folder:  rsync -av <this folder>/ <user>@<cluster>:<path>/<run name>/\n"
        "                        (<path> must exist on the cluster: mkdir -p <path>)\n"
        f"  2. On the cluster:    cd <path>/<run name> && source {ENV_FILENAME} && "
        f"bash {RUN_SCRIPT_FILENAME} --dry-run\n"
        f"{jar_note}"
        f"  3A. One job:         sbatch {SLURM_RUN_FILENAME}\n"
        f"  3B. Array per generation: bash {RUN_SCRIPT_FILENAME} --prepare-only, submit the\n"
        f"      sbatch line(s) it prints, and repeat once the array has finished.\n"
        "  4. Copy the results back: "
        f"rsync -av <user>@<cluster>:<path>/<run name>/{spec.paths.output_dir}/final_* .\n"
        f"  Progress: cat {spec.paths.output_dir}/run_status.txt  (running, waiting, finished,\n"
        "  stopped or failed, with the reason). Logs go to slurm_logs/.\n"
        f"  Edit {ENV_FILENAME} or the #SBATCH lines if a job fails.\n\n"
        "Setup\n"
        f"  {len(spec.parameters)} perturbed parameters, {len(spec.metrics)} target metrics "
        "(median or SD across seeds)\n"
        f"  {hp.n_particles} particles x {hp.n_generations} generations, "
        f"{sim.seeds} seeds per particle\n"
        f"  ARCADE inputs  -> {spec.paths.input_dir}/\n"
        f"  ARCADE outputs -> {spec.paths.output_dir}/\n\n"
        "Result\n"
        f"  After {hp.n_generations} generations the run writes\n"
        f"  {spec.paths.output_dir}/final_particles.csv   final-generation particles: parameter\n"
        "      values, random-forest weights, target metrics\n"
        f"  {spec.paths.output_dir}/final_candidates.csv  one particle per particle-density\n"
        "      maximum (separate regions that fit the targets); candidate 1 is at the\n"
        "      highest density\n"
        f"  {spec.paths.output_dir}/final_summary.png     weighted parameter and metric histograms\n"
        "  The sampler omits the proposal-density correction of ABC-SMC, so these weighted\n"
        "  particles are not a calibrated posterior.\n"
    )


def export_run(
    spec: RunSpec,
    run_dir: Path,
    source_template: Path,
    source_custom_file: Optional[Path] = None,
    overwrite: bool = False,
    copy_jar: bool = False,
) -> Path:
    """Write a self-contained run directory and return the path of its run_spec.json.

    With ``copy_jar`` the ARCADE JAR is copied into ``run_dir`` and ``jar_path`` becomes
    its file name, so the folder runs unchanged after it is copied to a cluster; without
    it ``jar_path`` is stored as an absolute path.

    Raises ExportError when the spec is invalid or a source file is missing, and
    RunDirConflict when ``run_dir`` already holds a different run_spec.json and
    ``overwrite`` is False. Re-exporting an identical spec is allowed.
    """
    run_dir = Path(run_dir).expanduser().resolve()
    source_template = Path(source_template).expanduser().resolve()
    custom_src = Path(source_custom_file).expanduser().resolve() if source_custom_file else None

    problems = spec.validate()
    if problems:
        raise ExportError("The run setup is not valid:\n- " + "\n- ".join(problems))
    if not source_template.is_file():
        raise ExportError(f"Template not found: {source_template}")
    uses_custom = any(m.source == "custom" for m in spec.metrics)
    if uses_custom and custom_src is None:
        raise ExportError("Custom metrics are selected but no custom metrics file is set.")
    if custom_src is not None and not custom_src.is_file():
        raise ExportError(f"Custom metrics file not found: {custom_src}")
    jar_src: Optional[Path] = None
    if copy_jar:
        jar_src = Path(_absolute_jar(spec)) if spec.jar_path else None
        if jar_src is None or not jar_src.is_file():
            raise ExportError(f"Cannot copy the ARCADE JAR: {jar_src} does not exist.")
        if jar_src.name in _RESERVED_NAMES:
            raise ExportError(f"The ARCADE JAR may not be named {jar_src.name}.")
    code_srcs: list[Path] = []
    taken = _RESERVED_NAMES | {spec.paths.input_dir, spec.paths.output_dir, "slurm_logs"}
    if jar_src is not None:
        taken = taken | {jar_src.name}
    for entry in spec.analysis_code:
        src = spec.resolve(entry)
        assert src is not None
        src = src.resolve()
        if not src.exists():
            raise ExportError(f"Analysis code not found: {src}")
        if src.is_file() and src.suffix != ".py":
            raise ExportError(f"Analysis code must be a .py file or a folder: {src}")
        if src.name in taken:
            raise ExportError(
                f"Analysis code {src.name!r} would overwrite a run-directory file; rename it."
            )
        code_srcs.append(src)

    out = replace(
        spec,
        template_path=TEMPLATE_FILENAME,
        jar_path=jar_src.name if jar_src is not None else _absolute_jar(spec),
        custom_metrics_file=CUSTOM_METRICS_FILENAME if custom_src else None,
        analysis_code=[src.name for src in code_srcs],
        base_dir=None,
    )
    _check_target(run_dir, out, overwrite)

    run_dir.mkdir(parents=True, exist_ok=True)
    _write_template(source_template, run_dir / TEMPLATE_FILENAME, out.simulation)
    custom_dest = run_dir / CUSTOM_METRICS_FILENAME
    if custom_src is not None and not _same_file(custom_src, custom_dest):
        shutil.copyfile(custom_src, custom_dest)
    if jar_src is not None and not _same_file(jar_src, run_dir / jar_src.name):
        shutil.copyfile(jar_src, run_dir / jar_src.name)
    for src in code_srcs:
        _copy_analysis_code(src, run_dir / src.name)

    spec_path = run_dir / SPEC_FILENAME
    save_spec(out, spec_path)
    for name, text, executable in (
        (RUN_SCRIPT_FILENAME, _run_script(), True),
        (SLURM_RUN_FILENAME, _slurm_run_script(out), True),
        (SLURM_ARRAY_FILENAME, _slurm_array_script(out), True),
        (ENV_FILENAME, _env_script(out.cluster), False),
    ):
        script = run_dir / name
        script.write_text(text)
        if executable:
            script.chmod(script.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    (run_dir / "slurm_logs").mkdir(exist_ok=True)
    (run_dir / README_FILENAME).write_text(_readme(out))
    return spec_path


def load_run(run_spec_path: Path) -> RunSpec:
    """Load a run_spec.json (paths resolve against its folder via ``RunSpec.resolve``)."""
    return load_spec(Path(run_spec_path))
