"""Run an exported GUI setup: ``python -m inverse_design.gui.run <run_dir>/run_spec.json``.

Runs the paper's random-forest-weighted sequential calibration for ARCADE (DRF weights,
the published perturbation kernel, a Sobol first generation) with the parameters and
metrics chosen in the GUI. The output is a generation-N particle set with random-forest
weights; the sampler omits the proposal-density correction, so the weights are not
calibrated probabilities.

Re-running the same command resumes: finished simulations and finished generations are
skipped. ``--prepare-only`` writes the next generation's ARCADE inputs and exits (run the
simulations elsewhere, then re-run this command); ``--dry-run`` checks the setup and
prints the plan without writing anything.

Layout (paths from the spec, relative to the run directory)::

    <input_dir>/iter_<g>/inputs/input_<i>.xml      ARCADE inputs
    <input_dir>/iter_<g>/parameter_log.csv         parameter values per input
    <input_dir>/iter_<g>/lineage.csv               parent of each particle (g >= 1)
    <output_dir>/iter_<g>/inputs/input_<i>/        ARCADE outputs
    <output_dir>/iter_<g>/all_param_df.csv         parameters (labels) + input_folder
    <output_dir>/iter_<g>/final_metrics.csv        metrics + input_folder
    <output_dir>/iter_<g>/weights.csv, ess.json    random-forest weights and ESS
    <output_dir>/param_columns.json                label -> template key
    <output_dir>/targets.json                      metric -> target
    <output_dir>/final_particles.csv               last generation: labels, weight, metrics
    <output_dir>/final_summary.png                 weighted parameter / metric histograms
    <output_dir>/final_candidates.csv              one particle per density maximum,
                                                   densest first (see gui.candidates)
    <output_dir>/run_status.txt                    state: running, waiting (prepare-only),
                                                   finished, stopped or failed
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import multiprocessing
import os
import signal
import sys
from pathlib import Path
from typing import Callable, Optional, Sequence

import numpy as np

from inverse_design.gui import _runner_core as core
from inverse_design.gui._lazy import LazyModule
from inverse_design.gui import constraints as constraints_mod
from inverse_design.gui._runner_core import (
    GuiRunLayout,
    PrepareOnlyStop,
    SpecError,
    write_status,
)
from inverse_design.gui.candidates import FINAL_CANDIDATES_CSV, METHOD_WEIGHT, find_candidates
from inverse_design.gui.spec import SPEC_FILENAME, RunSpec, java_xmx_warning, load_spec

logger = logging.getLogger("inverse_design.gui.run")
pd = LazyModule("pandas")  # loaded on first use: --dry-run does not need it

FINAL_SUMMARY_PNG = "final_summary.png"

# Snapshot sections that may change between resumed invocations.
_RESUMABLE_HYPERPARAMETERS = ("n_cpu", "n_generations")


class Terminated(BaseException):
    """SIGTERM arrived (Slurm time limit or scancel); raised so the status gets written."""


# The run directory of the run in progress, so the SIGTERM handler can record the stop
# at once: Slurm sends SIGKILL shortly after SIGTERM, before running ARCADE threads end.
_ACTIVE_LAYOUT: Optional[GuiRunLayout] = None
_TERMINATED_DETAIL = "terminated by SIGTERM (Slurm time limit or scancel); run it again to resume"


# Pool workers forked from the runner inherit its SIGTERM handler; only the runner itself
# records the stop and passes the signal on.
_MAIN_PID: Optional[int] = None


def _raise_terminated(signum, frame) -> None:  # noqa: ARG001 - signal handler signature
    if os.getpid() == _MAIN_PID:
        if _ACTIVE_LAYOUT is not None:
            write_status(_ACTIVE_LAYOUT, "stopped", _TERMINATED_DETAIL)
        # Slurm signals only the job's top process: stop the pool workers too (each
        # kills its running ARCADE), so the runner exits before Slurm's SIGKILL.
        for child in multiprocessing.active_children():
            try:
                os.kill(child.pid, signal.SIGTERM)
            except OSError:
                pass
    raise Terminated()


def _status_on_exit(layout: GuiRunLayout, exc: BaseException) -> None:
    try:
        _write_exit_status(layout, exc)
    except OSError as err:  # never hide the original error behind a status-file error
        logger.warning("Could not write %s: %s", layout.run_status, err)


def _write_exit_status(layout: GuiRunLayout, exc: BaseException) -> None:
    if isinstance(exc, Terminated):
        write_status(layout, "stopped", _TERMINATED_DETAIL)
    elif isinstance(exc, KeyboardInterrupt):
        write_status(layout, "stopped", "interrupted; run it again to resume")
    elif isinstance(exc, SpecError):
        write_status(layout, "failed", "the run spec cannot be run: " + "; ".join(exc.problems))
    else:
        write_status(layout, "failed", f"{type(exc).__name__}: {exc}")


# --------------------------------------------------------------------------------------
# Checks
# --------------------------------------------------------------------------------------


def check_spec(spec: RunSpec, *, need_java: bool = True) -> list[str]:
    """Every reason ``spec`` cannot be run (empty list = OK)."""
    problems = list(spec.validate())
    labels = [p.label for p in spec.parameters]
    keys = [p.key for p in spec.parameters]
    names = [m.name for m in spec.metrics]
    for what, items in (("parameter label", labels), ("parameter key", keys), ("metric", names)):
        dupes = sorted({x for x in items if items.count(x) > 1})
        if dupes:
            problems.append(f"Duplicate {what}(s): {', '.join(dupes)}.")
    if core.INPUT_FOLDER in labels:
        problems.append(f"{core.INPUT_FOLDER!r} cannot be used as a parameter label.")
    for m in spec.metrics:
        if not math.isfinite(m.target):
            problems.append(f"{m.name}: target must be a finite number.")
    hp = spec.hyperparameters
    if hp.rf_type != "DRF":
        problems.append(f"rf_type {hp.rf_type!r} is not supported; the ARCADE pipeline uses DRF.")
    if hp.criterion not in ("CART", "MMD"):
        problems.append(f"criterion must be CART or MMD, not {hp.criterion!r}.")
    if hp.n_trees < 1 or hp.min_samples_leaf < 1 or hp.n_cpu < 1:
        problems.append("n_trees, min_samples_leaf and n_cpu must be at least 1.")

    template = spec.resolve(spec.template_path)
    if template is None or not template.is_file():
        problems.append(f"Template not found: {template}")
    jar = spec.resolve(spec.jar_path)
    if jar is None or not jar.is_file():
        problems.append(f"ARCADE JAR not found: {jar}")
    custom = spec.resolve(spec.custom_metrics_file)
    if custom is not None and not custom.is_file():
        problems.append(f"Custom metrics file not found: {custom}")
    if need_java:
        java_problem = core.java_problem()
        if java_problem is not None:
            problems.append(java_problem)
    if not problems:
        problems += core.validate_against_plugins(spec)
    return problems


def _snapshot(spec: RunSpec) -> dict:
    d = spec.to_dict()
    return {
        "simulation": d["simulation"],
        "parameters": d["parameters"],
        "metrics": d["metrics"],
        "hyperparameters": {
            k: v for k, v in d["hyperparameters"].items() if k not in _RESUMABLE_HYPERPARAMETERS
        },
    }


def _check_resume_compatible(spec: RunSpec, layout: GuiRunLayout) -> None:
    """Refuse to resume a run directory that was started with a different setup."""
    path = layout.spec_snapshot
    if not path.exists():
        return
    old = json.loads(path.read_text())
    new = _snapshot(spec)
    changed = [k for k in new if old.get(k) != new[k]]
    if changed:
        raise SpecError(
            [
                f"{layout.output_root} was started with different {', '.join(changed)}. "
                "Use a new output directory, or restore the original settings to resume."
            ]
        )


# --------------------------------------------------------------------------------------
# Plan / progress
# --------------------------------------------------------------------------------------


def _generation_status(layout: GuiRunLayout, g: int, n: int) -> str:
    if layout.final_metrics(g).exists():
        return "analysed"
    if core.inputs_complete(layout, g, n):
        done = sum(layout.sim_dir(g, i).is_dir() for i in range(1, n + 1))
        return f"inputs written, {done}/{n} simulation folders"
    return "not started"


def format_plan(spec: RunSpec) -> str:
    """Human-readable summary of what ``run`` would do."""
    sim, hp = spec.simulation, spec.hyperparameters
    layout = GuiRunLayout.from_spec(spec)
    java = core.find_java()
    if java is not None:
        version = core.java_version(java)
        java = f"{java} (Java {version})" if version is not None else java
    lines = [
        "ARCADE calibration plan",
        f"  template      {spec.resolve(spec.template_path)}",
        f"  ARCADE JAR    {spec.resolve(spec.jar_path)}",
        f"  java          {java or 'NOT FOUND'}",
        f"  java heap     {'-Xmx' + spec.java_xmx if spec.java_xmx else 'JVM default (no -Xmx)'}",
    ]
    heap_warning = java_xmx_warning(spec.java_xmx, spec.cluster.mem_per_cpu)
    if heap_warning is not None:
        lines.append(f"  WARNING       {heap_warning}")
    if spec.custom_metrics_file:
        lines.append(f"  custom file   {spec.resolve(spec.custom_metrics_file)}")
    lines += [
        f"  inputs        {layout.input_root}",
        f"  outputs       {layout.output_root}",
        "",
        f"Parameters ({len(spec.parameters)}, uniform ranges; others keep template values):",
    ]
    width = max([len(p.label) for p in spec.parameters] + [5])
    for p in spec.parameters:
        lines.append(
            f"  {p.label:<{width}}  [{p.min:.6g}, {p.max:.6g}]  template {p.xml_value:.6g}"
            f"  ({p.key})"
        )
    template = spec.resolve(spec.template_path)
    try:
        constraints = constraints_mod.template_order_constraints(spec.parameters, template)
    except Exception:  # unreadable template: validation reports it
        constraints = []
    if constraints:
        lines.append("UNIFORM order constraints (proposals breaking them are rejected):")
        lines += [f"  {c.describe()}" for c in constraints]
    lines.append(f"Metrics ({len(spec.metrics)}):")
    width = max([len(m.name) for m in spec.metrics] + [5])
    for m in spec.metrics:
        lines.append(f"  {m.name:<{width}}  target {m.target:.6g}  ({m.source})")
    n, gens = hp.n_particles, hp.n_generations
    lines += [
        "Simulation:",
        f"  {sim.seeds} seeds per particle, {sim.ticks / 1440:g} days, snapshots every "
        f"{sim.interval / 60:g} h, radius {sim.radius}, margin {sim.margin}",
        "Sampler (random-forest-weighted sequential calibration):",
        f"  {n} particles x {gens} generations = {n * gens} particles, "
        f"{n * gens * sim.seeds} ARCADE replicates",
        f"  generation 0: Sobol draw{'' if core.is_power_of_two(n) else ' (not a power of 2)'}"
        f"; later: {hp.rf_type} weights ({hp.n_trees} trees, min leaf {hp.min_samples_leaf}, "
        f"{hp.criterion}) + perturbation kernel inside the ranges",
        f"  random_state {hp.random_state}, {hp.n_cpu} CPUs per node",
        f"Slurm (sbatch slurm_run.sh): up to {spec.cluster.n_nodes(hp.n_cpu)} nodes x "
        f"{hp.n_cpu} CPUs ({spec.cluster.total_cpus} CPUs at once) per generation",
    ]
    warnings = constraints_mod.simulation_warnings(sim)
    warnings += constraints_mod.order_problems(spec.parameters, constraints)[1]
    if warnings:
        lines.append("Warnings:")
        lines += [f"  ! {w}" for w in warnings]
    lines += [
        "Progress:",
    ]
    lines += [f"  iter_{g}: {_generation_status(layout, g, n)}" for g in range(gens)]
    return "\n".join(lines)


# --------------------------------------------------------------------------------------
# Run
# --------------------------------------------------------------------------------------


def _write_run_metadata(spec: RunSpec, layout: GuiRunLayout) -> None:
    layout.output_root.mkdir(parents=True, exist_ok=True)
    layout.input_root.mkdir(parents=True, exist_ok=True)
    layout.param_columns_json.write_text(
        json.dumps({p.label: p.key for p in spec.parameters}, indent=2) + "\n"
    )
    layout.targets_json.write_text(
        json.dumps({m.name: m.target for m in spec.metrics}, indent=2) + "\n"
    )
    if not layout.spec_snapshot.exists():
        layout.spec_snapshot.write_text(json.dumps(_snapshot(spec), indent=2) + "\n")


def weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    """Median of ``values`` under ``weights`` (NaN values ignored)."""
    mask = np.isfinite(values) & np.isfinite(weights)
    values, weights = values[mask], weights[mask]
    if len(values) == 0 or weights.sum() <= 0:
        return float("nan")
    order = np.argsort(values)
    cum = np.cumsum(weights[order])
    return float(values[order][np.searchsorted(cum, 0.5 * cum[-1])])


def write_final_particles(model: core.GuiABCSMCRF, spec: RunSpec, layout: GuiRunLayout) -> Path:
    """Write the last generation's particles (labels, weight, target metrics)."""
    g = len(model.parameter_samples) - 1
    labels = [p.label for p in spec.parameters]
    df = pd.DataFrame(np.asarray(model.parameter_samples[-1], dtype=float), columns=labels)
    df.insert(0, core.INPUT_FOLDER, [f"input_{i}" for i in model.particle_ids[-1]])
    df["weight"] = np.asarray(model.weights[-1], dtype=float)
    metric_names = [m.name for m in spec.metrics]
    metrics = pd.read_csv(layout.final_metrics(g))[[core.INPUT_FOLDER, *metric_names]]
    df = df.merge(metrics, on=core.INPUT_FOLDER, how="left")
    df.insert(0, "generation", g)
    core.write_csv_atomic(df, layout.final_particles_csv)
    return layout.final_particles_csv


def format_summary(spec: RunSpec, layout: GuiRunLayout, particles: pd.DataFrame) -> str:
    from inverse_design.rf.smc_provenance import effective_sample_size

    g = int(particles["generation"].iloc[0]) if len(particles) else 0
    w = particles["weight"].to_numpy(dtype=float)
    lines = [
        f"Generation-{g} particle set with random-forest weights: {len(particles)} particles, "
        f"ESS {effective_sample_size(w):.1f}",
        f"  written to {layout.final_particles_csv}",
        "  (The sampler omits the proposal-density correction; the weights are not "
        "calibrated probabilities.)",
        "",
    ]
    width = max([len(m.name) for m in spec.metrics] + [6])
    lines.append(f"  {'metric':<{width}}  {'target':>12}  {'median':>12}  {'wtd median':>12}")
    for m in spec.metrics:
        v = particles[m.name].to_numpy(dtype=float)
        median = float(np.nanmedian(v)) if np.isfinite(v).any() else float("nan")
        lines.append(
            f"  {m.name:<{width}}  {m.target:>12.6g}  {median:>12.6g}  "
            f"{weighted_median(v, w):>12.6g}"
        )
    return "\n".join(lines)


def run(
    spec: RunSpec,
    *,
    prepare_only: bool = False,
    n_cpu: Optional[int] = None,
    on_prepared: Optional[Callable[[PrepareOnlyStop], str]] = None,
) -> Path:
    """Run (or resume) the calibration described by ``spec``.

    Returns ``final_particles.csv``; with ``prepare_only`` returns the input directory of
    the generation whose inputs were just prepared (or ``final_particles.csv`` when every
    generation is already finished). Raises :class:`SpecError` for an unusable spec.
    Every outcome is recorded in ``<output_dir>/run_status.txt``. With ``prepare_only``,
    ``on_prepared`` (the multi-node Slurm step) receives the prepared generation and
    returns the status line to record.
    """
    global _ACTIVE_LAYOUT
    layout = GuiRunLayout.from_spec(spec)
    _ACTIVE_LAYOUT = layout
    try:
        return _run(spec, layout, prepare_only=prepare_only, n_cpu=n_cpu, on_prepared=on_prepared)
    except BaseException as exc:
        _status_on_exit(layout, exc)
        raise
    finally:
        _ACTIVE_LAYOUT = None


def _run(
    spec: RunSpec,
    layout: GuiRunLayout,
    *,
    prepare_only: bool,
    n_cpu: Optional[int],
    on_prepared: Optional[Callable[[PrepareOnlyStop], str]] = None,
) -> Path:
    problems = check_spec(spec, need_java=not prepare_only)
    if problems:
        raise SpecError(problems)
    _check_resume_compatible(spec, layout)
    _write_run_metadata(spec, layout)
    write_status(layout, "running", "starting" + (" (--prepare-only)" if prepare_only else ""))

    from inverse_design.utils import create_input_files as cif

    hp = spec.hyperparameters
    model = core.GuiABCSMCRF(spec, layout, prepare_only=prepare_only, n_cpu=n_cpu)
    # The paper's kernel draws from numpy's global RNG; seed it so runs are reproducible.
    np.random.seed(hp.random_state)
    previous_override = cif.get_particle_count()
    # A power-of-two count keeps the paper's random_base2 Sobol path.
    cif.set_particle_count(None if core.is_power_of_two(hp.n_particles) else hp.n_particles)
    try:
        model.fit(
            [m.name for m in spec.metrics],
            [float(m.target) for m in spec.metrics],
            str(layout.input_root),
            str(layout.output_root),
            str(spec.resolve(spec.jar_path)),
            [],
            "gui",
        )
    except PrepareOnlyStop as stop:
        print(
            f"Prepared iter_{stop.generation}: {stop.pending} simulations pending.\n"
            f"  ARCADE inputs: {stop.input_dir / 'inputs'}\n"
            f"  Outputs go to {layout.iter_out(stop.generation) / 'inputs'}."
        )
        if on_prepared is not None:
            detail = on_prepared(stop)
            print(f"  {detail}")
        else:
            print(
                "  Run them, then re-run this command. On Slurm, 'sbatch slurm_run.sh' "
                "does every generation for you across nodes."
            )
            detail = (
                f"iter_{stop.generation}: inputs prepared, {stop.pending} simulations "
                "pending; run them, then run.sh --prepare-only again"
            )
        write_status(layout, "waiting", detail)
        return stop.input_dir
    finally:
        cif.set_particle_count(previous_override)

    path = write_final_particles(model, spec, layout)
    if prepare_only:
        print("All generations are already finished; nothing to prepare.")
    particles = pd.read_csv(path)
    print(format_summary(spec, layout, particles))
    write_summary(spec, layout, particles)
    write_candidates(spec, layout, particles)
    write_status(
        layout,
        "finished",
        f"generation {int(particles['generation'].iloc[0]) if len(particles) else '?'}: "
        f"{path.name}, {FINAL_CANDIDATES_CSV} and {FINAL_SUMMARY_PNG} written",
    )
    return path


def format_candidates(spec: RunSpec, candidates: pd.DataFrame) -> str:
    """Describe the candidates: how many maxima, and candidate 1's metrics vs targets."""
    if candidates.empty:
        return "  No candidate: no particle has every metric."
    best = candidates.iloc[0]
    if best["method"] == METHOD_WEIGHT:
        head = (
            "  Too few particles or parameters to estimate density maxima; candidate 1 is "
            f"the highest-weight particle ({best[core.INPUT_FOLDER]})."
        )
    else:
        n = len(candidates)
        found = (
            "1 particle-density maximum"
            if n == 1
            else f"{n} particle-density maxima (separate regions of parameter space)"
        )
        head = (
            f"  {found} in the last generation. Candidate 1, at the highest density "
            f"({int(best['n_particles'])} particles nearby), is {best[core.INPUT_FOLDER]}; "
            "compare its metrics with the targets below."
        )
    width = max([len(m.name) for m in spec.metrics] + [6])
    lines = [head, f"  {'metric':<{width}}  {'target':>12}  {'candidate 1':>12}"]
    for m in spec.metrics:
        lines.append(f"  {m.name:<{width}}  {m.target:>12.6g}  {float(best[m.name]):>12.6g}")
    return "\n".join(lines)


def write_candidates(
    spec: RunSpec, layout: GuiRunLayout, particles: pd.DataFrame
) -> Optional[Path]:
    """Write ``final_candidates.csv`` next to final_particles.csv; an error only warns."""
    target = layout.output_root / FINAL_CANDIDATES_CSV
    try:
        candidates = find_candidates(
            particles, [p.label for p in spec.parameters], [m.name for m in spec.metrics]
        )
        core.write_csv_atomic(candidates, target)
    except Exception as exc:  # final_particles.csv is the result; this is a convenience
        logger.warning("Could not write %s: %s", target, exc)
        return None
    print(f"\n  representative parameter sets: {target}")
    print(format_candidates(spec, candidates))
    return target


def write_summary(spec: RunSpec, layout: GuiRunLayout, particles: pd.DataFrame) -> Optional[Path]:
    """Write ``final_summary.png`` next to final_particles.csv; a plotting error only warns."""
    from inverse_design.gui.summary_plot import write_summary_figure

    target = layout.output_root / FINAL_SUMMARY_PNG
    try:
        out = write_summary_figure(spec, particles, target)
    except Exception as exc:  # the CSV is the result; the figure is a convenience
        logger.warning("Could not write %s: %s", target, exc)
        return None
    print(f"  summary figure: {out}")
    return out


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m inverse_design.gui.run",
        description="Run an ARCADE calibration exported by the GUI (resumes automatically).",
    )
    p.add_argument("spec", type=Path, help=f"path to {SPEC_FILENAME} (or its run directory)")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument(
        "--dry-run", action="store_true", help="check the setup, print the plan, and exit"
    )
    mode.add_argument(
        "--prepare-only",
        action="store_true",
        help="write the next generation's ARCADE inputs and exit without simulating",
    )
    mode.add_argument(
        "--slurm-step",
        action="store_true",
        help="(slurm_run.sh) prepare the next generation and submit its node jobs",
    )
    p.add_argument(
        "--n-cpu",
        type=int,
        default=None,
        help="override the spec's n_cpu (with --slurm-step: the step job's own CPUs only)",
    )
    p.add_argument("-q", "--quiet", action="store_true", help="only log warnings")
    return p


def _packed_env_report() -> tuple[str, Optional[str]]:
    """``(plan line, problem or None)`` about ``<env>.tar.zst`` (see ``gui.pack_env``)."""
    import shutil

    from inverse_design.gui import pack_env

    env = pack_env.active_env()
    if env is None:
        return "", None
    state = pack_env.status(env)
    archive = pack_env.archive_path(env)
    fix = "python -m inverse_design.gui.pack_env"
    if state == "current":
        return (
            f"\nPython environment: {env}, packed ({archive.name}): jobs start from local disk",
            None,
        )
    if state == "stale":
        return "", (
            f"{archive} is older than {env} (packages changed since it was packed), so Slurm "
            f"jobs would run the old packages. Run '{fix}' again, or delete {archive.name} "
            f"and its .json to use {env.name} directly."
        )
    if shutil.which("sbatch") is None:
        return "", None
    return (
        f"\nTip: '{fix}' packs {env.name} so each Slurm job starts in seconds instead of "
        "minutes (once, and again after installing packages).",
        None,
    )


def dry_run_report(spec: RunSpec) -> tuple[bool, str]:
    """``(runnable, text)``: the plan of ``spec`` plus any problems (as ``--dry-run`` prints)."""
    line, packed_problem = _packed_env_report()
    text = format_plan(spec) + line
    problems = check_spec(spec, need_java=True)
    if packed_problem:
        problems.append(packed_problem)
    if problems:
        return False, text + "\n\nProblems:\n" + "\n".join(f"  - {p}" for p in problems)
    return True, text + "\n\nOK: the setup is runnable."


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _parser().parse_args(argv)
    logging.basicConfig(
        level=logging.WARNING if args.quiet else logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )
    spec_path = args.spec / SPEC_FILENAME if args.spec.is_dir() else args.spec
    try:
        spec = load_spec(spec_path)
    except FileNotFoundError:
        print(f"error: run spec not found: {spec_path}", file=sys.stderr)
        return 2
    except (ValueError, KeyError, TypeError) as exc:
        print(f"error: cannot read run spec {spec_path}: {exc}", file=sys.stderr)
        return 2
    if args.n_cpu is not None:
        if args.n_cpu < 1:
            print("error: --n-cpu must be at least 1", file=sys.stderr)
            return 2
        if not args.slurm_step:  # a step keeps n_cpu: the node jobs' size, not its own
            spec.hyperparameters.n_cpu = args.n_cpu

    if args.dry_run:
        ok, text = dry_run_report(spec)
        print(text, file=sys.stdout if ok else sys.stderr)
        return 0 if ok else 2

    global _MAIN_PID
    _MAIN_PID = os.getpid()
    signal.signal(signal.SIGTERM, _raise_terminated)
    try:
        if args.slurm_step:
            from inverse_design.gui import slurm_chain

            run(
                spec,
                prepare_only=True,
                n_cpu=args.n_cpu,
                on_prepared=lambda stop: slurm_chain.submit_generation(spec, stop),
            )
        else:
            run(spec, prepare_only=args.prepare_only)
    except Terminated:
        print(
            "Terminated (time limit or scancel); re-run the same command to resume.",
            file=sys.stderr,
        )
        return 143
    except SpecError as exc:
        print(f"error: the run spec cannot be run:\n{exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("Interrupted; re-run the same command to resume.", file=sys.stderr)
        return 130
    except (RuntimeError, FileNotFoundError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
