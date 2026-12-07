"""Engine behind ``python -m inverse_design.gui.run``.

:class:`~inverse_design.gui._sampler.GuiABCSMCRF` (``core.GuiABCSMCRF``) subclasses the paper's :class:`~inverse_design.rf.abc_smc_rf_arcade.ABCSMCRF`
and replaces only the ARCADE-specific steps: writing input XMLs from a generic template,
running the simulations, and reading metrics/parameters from the GUI's metric plugin.
``fit``, ``_build_rf_model`` (DRF), ``_compute_weights``, ``_remove_invalid_rows``,
``normalize_statistics`` and the weights/ESS provenance are inherited unchanged; the
perturbation kernel is the paper's (``rf.perturbation.perturbation_kernel``, re-exported by
``arcade_example``) and generation 0
uses the paper's Sobol helper.

The result of a run is a generation-N particle set with random-forest weights. The sampler
omits the proposal-density correction, so the weights are not calibrated probabilities.
"""

from __future__ import annotations

import concurrent.futures
import datetime
import hashlib
import importlib
import json
import logging
import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np

from inverse_design.gui import constraints as order, metrics_plugin, xml_template
from inverse_design.gui._lazy import LazyModule
from inverse_design.gui.spec import MetricSpec, ParameterSpec, RunSpec, SimulationSettings
from inverse_design.io import ArcadeRunLayout
from inverse_design.rf.shard_support import (
    final_output_pattern,
    generation_is_analysed,
    prune_incomplete_outputs,
    sim_is_complete,
)
from inverse_design.rf.smc_provenance import (
    ESS_FILENAME,
    LINEAGE_FILENAME,
    WEIGHTS_FILENAME,
    particle_ids_from_folders,
    write_lineage,
)

# pandas, scipy and the sampler load on first use: ``run.sh --dry-run`` needs none of them.
pd = LazyModule("pandas")
_LAZY_ATTRIBUTES = {
    "GuiABCSMCRF": "inverse_design.gui._sampler",
    "ABCSMCRF": "inverse_design.rf.abc_smc_rf_arcade",
    "_sample_sobol_parameters": "inverse_design.utils.create_input_files",
    "_scale_sobol_values": "inverse_design.utils.create_input_files",
}


def __getattr__(name: str) -> Any:
    """``core.GuiABCSMCRF`` and the Sobol helpers, imported when first used."""
    module = _LAZY_ATTRIBUTES.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(importlib.import_module(module), name)


logger = logging.getLogger(__name__)

PARAMETER_LOG_CSV = "parameter_log.csv"
PARAM_COLUMNS_JSON = "param_columns.json"
FINAL_PARTICLES_CSV = "final_particles.csv"
SPEC_SNAPSHOT_JSON = "run_spec_used.json"
INPUT_FOLDER = "input_folder"
STD_SUFFIX = "_std"
# The ARCADE JAR is Java 11 bytecode (class file version 55); the paper ran Java 17.
MIN_JAVA_VERSION = 11

# The paper's kernel branches on config_params["perturbed_config"]; "cellular" is the
# branch for plain continuous parameters, which is what every GUI parameter is.
KERNEL_CONFIG: dict[str, Any] = {"perturbed_config": "cellular", "point_based": None}


class SpecError(ValueError):
    """The spec (or its files) cannot be run; ``problems`` lists every reason."""

    def __init__(self, problems: Sequence[str]):
        self.problems = list(problems)
        super().__init__("\n".join(f"- {p}" for p in self.problems))


class PrepareOnlyStop(Exception):
    """Raised to stop ``fit`` once a generation's inputs are on disk (``--prepare-only``)."""

    def __init__(self, generation: int, input_dir: Path, pending: int, missing: Sequence[int] = ()):
        self.generation = generation
        self.input_dir = input_dir
        self.pending = pending
        self.missing = list(missing)  # input numbers still to simulate
        super().__init__(f"iter_{generation}: {pending} simulations pending")


# --------------------------------------------------------------------------------------
# Layout
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class GuiRunLayout:
    """File locations of a GUI run; per-generation names follow ``ArcadeRunLayout``."""

    input_root: Path
    output_root: Path

    @classmethod
    def from_spec(cls, spec: RunSpec) -> "GuiRunLayout":
        return cls(spec.resolve(spec.paths.input_dir), spec.resolve(spec.paths.output_dir))

    @property
    def _out(self) -> ArcadeRunLayout:
        return ArcadeRunLayout.from_root(self.output_root)

    def iter_in(self, g: int) -> Path:
        return ArcadeRunLayout.from_root(self.input_root).iter_k_dir(g)

    def iter_out(self, g: int) -> Path:
        return self._out.iter_k_dir(g)

    def input_xml(self, g: int, i: int) -> Path:
        return self.iter_in(g) / "inputs" / f"input_{i}.xml"

    def sim_dir(self, g: int, i: int) -> Path:
        return self.iter_out(g) / "inputs" / f"input_{i}"

    def parameter_log(self, g: int) -> Path:
        return self.iter_in(g) / PARAMETER_LOG_CSV

    def lineage(self, g: int) -> Path:
        return self.iter_in(g) / LINEAGE_FILENAME

    def final_metrics(self, g: int) -> Path:
        return self._out.final_metrics_csv(f"iter_{g}")

    def all_param_df(self, g: int) -> Path:
        return self._out.all_param_df_csv(f"iter_{g}")

    def weights(self, g: int) -> Path:
        return self.iter_out(g) / WEIGHTS_FILENAME

    def ess(self, g: int) -> Path:
        return self.iter_out(g) / ESS_FILENAME

    @property
    def targets_json(self) -> Path:
        return self._out.targets_json()

    @property
    def param_columns_json(self) -> Path:
        return self.output_root / PARAM_COLUMNS_JSON

    @property
    def final_particles_csv(self) -> Path:
        return self.output_root / FINAL_PARTICLES_CSV

    @property
    def spec_snapshot(self) -> Path:
        return self.output_root / SPEC_SNAPSHOT_JSON

    @property
    def run_status(self) -> Path:
        return self.output_root / RUN_STATUS_TXT


# --------------------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------------------


def metric_base_name(name: str) -> str:
    """``doub_time_std`` -> ``doub_time``; other names pass through."""
    return name[: -len(STD_SUFFIX)] if name.endswith(STD_SUFFIX) else name


def metric_requests(metrics: Sequence[MetricSpec]) -> tuple[list[str], list[str]]:
    """Unique base names to request from the plugin, split into (builtin, custom)."""
    builtin: list[str] = []
    custom: list[str] = []
    for m in metrics:
        bucket = builtin if m.source == "builtin" else custom
        base = metric_base_name(m.name)
        if base not in bucket:
            bucket.append(base)
    return builtin, custom


def sobol_power_for(n_particles: int) -> int:
    """Smallest power of two holding ``n_particles`` (exact for power-of-two counts)."""
    return max(0, int(np.ceil(np.log2(n_particles))))


def is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def box_prior_pdf(
    params: np.ndarray,
    param_columns: Sequence[str],
    param_ranges: Mapping[str, tuple[float, float]],
    config_params: Optional[Mapping[str, Any]] = None,
    *,
    constraints: Sequence[order.OrderConstraint] = (),
) -> float:
    """Uniform prior on the [min, max] box: 1.0 inside, 0.0 outside.

    Every perturbed parameter is range-checked (Step 8 of the sampler), and every
    UNIFORM pair in ``constraints`` must keep MIN <= MAX. Only positivity matters to the
    sampler (``prior_density > 0``), so the constant density is not computed (a product of
    many 1/range factors can underflow to zero).
    """
    columns = list(param_columns)
    for name, (lo, hi) in param_ranges.items():
        value = float(params[columns.index(name)])
        if not lo <= value <= hi:
            return 0.0
    if constraints:
        values = {name: float(params[i]) for i, name in enumerate(columns)}
        if not all(c.holds(values) for c in constraints):
            return 0.0
    return 1.0


def constrained_sobol(
    param_ranges: Mapping[str, tuple[float, float]],
    labels: Sequence[str],
    sobol_power: int,
    seed: int,
    constraints: Sequence[order.OrderConstraint],
    max_doublings: int = 10,
) -> np.ndarray:
    """Generation-0 Sobol draw whose rows all satisfy ``constraints``.

    The first draw is the paper's (``_sample_sobol_parameters``, which honours the
    particle-count override). If some rows break MIN <= MAX, the same scrambled sequence
    (same seed) is extended and the first valid rows, in sequence order, are kept.
    """
    from scipy.stats import qmc

    from inverse_design.utils.create_input_files import (
        _sample_sobol_parameters,
        _scale_sobol_values,
    )

    samples = _sample_sobol_parameters(dict(param_ranges), sobol_power, seed)
    values = np.column_stack([samples[label] for label in labels])
    n_rows = len(values)
    mask = order.order_mask(values, labels, constraints)
    if mask.all():
        return values
    bounds = [param_ranges[label] for label in labels]
    for doubling in range(1, max_doublings + 1):
        unit = qmc.Sobol(d=len(labels), scramble=True, seed=seed).random(n=n_rows * 2**doubling)
        values = np.column_stack(
            [_scale_sobol_values(unit[:, j], lo, hi) for j, (lo, hi) in enumerate(bounds)]
        )
        valid = values[order.order_mask(values, labels, constraints)]
        if len(valid) >= n_rows:
            return valid[:n_rows]
    raise RuntimeError(
        f"Only {len(valid)} of {len(values)} Sobol points keep MIN <= MAX for the UNIFORM "
        "parameters; widen or separate their ranges."
    )


RUN_STATUS_TXT = "run_status.txt"
RUN_STATES = ("running", "waiting", "finished", "stopped", "failed")


def write_status(layout: GuiRunLayout, state: str, detail: str) -> None:
    """Overwrite ``run_status.txt``: what run.sh is doing now, or how it last ended.

    Written only by run.sh (never by the array tasks), atomically, as three lines::

        state: running|waiting|finished|stopped|failed
        detail: <one line>
        updated: <local time, ISO 8601>
    """
    if state not in RUN_STATES:
        raise ValueError(f"unknown run state {state!r}")
    path = layout.run_status
    path.parent.mkdir(parents=True, exist_ok=True)
    now = datetime.datetime.now().isoformat(timespec="seconds")
    detail = " ".join(str(detail).split())
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(f"state: {state}\ndetail: {detail}\nupdated: {now}\n")
    os.replace(tmp, path)


def write_csv_atomic(df: pd.DataFrame, path: Path) -> None:
    """Write ``df`` so a reader never sees a half-written file (files double as markers)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def inputs_complete(layout: GuiRunLayout, g: int, n: int) -> bool:
    """True when generation ``g`` has its parameter log and all ``n`` input XMLs."""
    log = layout.parameter_log(g)
    if not log.exists():
        return False
    try:
        if len(pd.read_csv(log)) != n:
            return False
    except (pd.errors.EmptyDataError, pd.errors.ParserError):
        return False
    return all(layout.input_xml(g, i).exists() for i in range(1, n + 1))


def find_java() -> Optional[str]:
    """Path of the ``java`` executable on PATH, or None."""
    return shutil.which("java")


def java_version(java: str) -> Optional[int]:
    """Major version of ``java`` (8 for 1.8, 17 for 17.0.8), or None if unknown."""
    try:
        out = subprocess.run(
            [java, "-version"], capture_output=True, text=True, timeout=60, check=False
        )
    except (OSError, subprocess.SubprocessError):
        return None
    match = re.search(r'version "(\d+)(?:\.(\d+))?', out.stderr + out.stdout)
    if match is None:
        return None
    major = int(match.group(1))
    if major == 1 and match.group(2) is not None:  # 1.8 -> 8
        major = int(match.group(2))
    return major


def java_problem() -> Optional[str]:
    """Why the ``java`` on PATH cannot run ARCADE, or None (also when its version is unknown)."""
    java = find_java()
    if java is None:
        return f"Java was not found on PATH; ARCADE needs Java {MIN_JAVA_VERSION} or newer."
    version = java_version(java)
    if version is not None and version < MIN_JAVA_VERSION:
        return (
            f"{java} is Java {version}; ARCADE needs Java {MIN_JAVA_VERSION} or newer "
            "(put a newer java first on PATH, e.g. in env.sh)."
        )
    return None


# --------------------------------------------------------------------------------------
# Model-specific steps (module-level so tests can replace them)
# --------------------------------------------------------------------------------------


def write_generation_inputs(
    template: Path,
    layout: GuiRunLayout,
    g: int,
    values: np.ndarray,
    parameters: Sequence[ParameterSpec],
    simulation: SimulationSettings,
) -> None:
    """Write ``input_<i>.xml`` for every row of ``values``, then ``parameter_log.csv``.

    The parameter log is written last and atomically: its presence marks the inputs as
    complete, and it is the source of the parameter values used in ``all_param_df.csv``.
    It records the values as written to the XML (``format_arcade_number`` rounding), the
    same way the paper's pipeline reads parameters back from its input files.
    """
    layout.iter_in(g).joinpath("inputs").mkdir(parents=True, exist_ok=True)
    written = np.array(
        [[float(xml_template.format_arcade_number(v)) for v in row] for row in values],
        dtype=float,
    ).reshape(len(values), len(parameters))
    for i, row in enumerate(written, start=1):
        particle = {p.key: float(v) for p, v in zip(parameters, row)}
        xml_template.write_particle_xml(template, layout.input_xml(g, i), particle, simulation)
    log = pd.DataFrame(written, columns=[p.label for p in parameters])
    log.insert(0, "file_name", [f"input_{i}.xml" for i in range(1, len(values) + 1)])
    write_csv_atomic(log, layout.parameter_log(g))
    logger.info("Wrote %d ARCADE inputs to %s", len(values), layout.iter_in(g) / "inputs")


def simulate_particles(
    inputs_dir: Path,
    output_dir: Path,
    jar_path: Path,
    indices: Sequence[int],
    n_cpu: int,
    java_xmx: Optional[str] = None,
) -> None:
    """Run ARCADE for ``inputs_dir/input_<i>.xml`` (i in ``indices``) via the paper's runner.

    ``java_xmx`` is forwarded as ``-Xmx`` (e.g. ``4096m``). ``None`` leaves the
    choice to ``run_simulations`` / ``$DED_JAVA_XMX``.
    """
    problem = java_problem()
    if problem is not None:
        raise RuntimeError(problem)
    if not Path(jar_path).is_file():
        raise RuntimeError(f"ARCADE JAR not found: {jar_path}")
    from inverse_design.examples.run_simulations import run_simulations

    # run_simulations logs to $DED_LOG_DIR/simulation_run.log (default: the cwd).
    restore = "DED_LOG_DIR" not in os.environ
    if restore:
        os.environ["DED_LOG_DIR"] = str(Path(output_dir).parent)
    try:
        run_simulations(
            input_dir=str(inputs_dir),
            output_dir=str(output_dir),
            jar_path=str(jar_path),
            max_workers=n_cpu,
            running_index=list(indices),
            java_xmx=java_xmx,
        )
    finally:
        if restore:
            os.environ.pop("DED_LOG_DIR", None)


_MetricJob = tuple[Path, Path, list[str], Optional[Path], list[str]]

# Metrics a Slurm node job computed for its own simulations, one JSON file per simulation:
# <iter_g>/node_metrics/input_<i>.json. The step job reads them instead of recomputing.
METRICS_CACHE_DIR = "node_metrics"


def metrics_cache_path(folder: Path) -> Path:
    folder = Path(folder)
    return folder.parent.parent / METRICS_CACHE_DIR / f"{folder.name}.json"


def _metrics_cache_key(job: _MetricJob) -> Optional[str]:
    """Identifies what the metrics depend on: the metric names, the custom metrics file
    and the simulation's final output; None when the simulation has no final output."""
    folder, input_xml, builtin, custom_file, custom = job
    pattern = final_output_pattern(input_xml)
    finals = sorted(folder.glob(pattern)) if pattern else []
    if not finals:
        return None
    digest = hashlib.sha256(
        json.dumps(
            [sorted(builtin), sorted(custom), finals[-1].name, finals[-1].stat().st_mtime_ns]
        ).encode()
    )
    if custom and custom_file is not None and Path(custom_file).is_file():
        digest.update(Path(custom_file).read_bytes())
    return digest.hexdigest()


def _cached_metrics(job: _MetricJob) -> Optional[dict]:
    path = metrics_cache_path(job[0])
    if not path.is_file():
        return None
    try:
        cached = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    if cached.get("key") != _metrics_cache_key(job):
        return None
    return dict(cached.get("metrics", {}))


def _compute_and_cache(job: _MetricJob) -> bool:
    """Compute one finished simulation's metrics and store them; False if unfinished."""
    if not sim_is_complete(job[0], job[1]):
        return False
    key = _metrics_cache_key(job)
    metrics = _metrics_for_folder(job)
    if key is None:
        return False
    path = metrics_cache_path(job[0])
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps({"key": key, "metrics": metrics}))
    tmp.replace(path)
    return True


def cache_metrics(
    folders: Sequence[Path],
    input_xmls: Sequence[Path],
    builtin: list[str],
    custom_file: Optional[Path],
    custom: list[str],
    n_cpu: int,
) -> int:
    """Compute and store the metrics of the finished simulations; return how many."""
    jobs = [(Path(f), Path(x), builtin, custom_file, custom) for f, x in zip(folders, input_xmls)]
    if n_cpu > 1 and len(jobs) > 1:
        with concurrent.futures.ProcessPoolExecutor(max_workers=min(n_cpu, len(jobs))) as pool:
            done = list(pool.map(_compute_and_cache, jobs))
    else:
        done = [_compute_and_cache(job) for job in jobs]
    return sum(done)


def _metrics_for_folder(job: _MetricJob) -> dict:
    folder, input_xml, builtin, custom_file, custom = job
    # Only finished simulations: a crashed run leaves a truncated trajectory, and the
    # metric plugin caches folder listings per process.
    if not sim_is_complete(folder, input_xml):
        if folder.is_dir():
            logger.warning("Simulation %s did not finish; treating it as invalid", folder.name)
        return {}
    cached = _cached_metrics(job)
    if cached is not None:
        return cached
    try:
        return dict(
            metrics_plugin.compute_particle_metrics(
                folder, builtin, custom_file if custom else None, custom
            )
        )
    except ValueError as exc:  # setup error (unknown metric, bad custom file): stop the run
        raise RuntimeError(f"Metric setup error: {exc}") from exc
    except Exception as exc:  # one broken particle must not abort a generation
        logger.warning("Metrics failed for %s: %s", folder.name, exc)
        return {}


def compute_metrics_table(
    folders: Sequence[Path],
    input_xmls: Sequence[Path],
    builtin: list[str],
    custom_file: Optional[Path],
    custom: list[str],
    columns: Sequence[str],
    n_cpu: int,
) -> pd.DataFrame:
    """One row per folder (NaN where a simulation failed), columns sorted + ``input_folder``."""
    jobs = [(Path(f), Path(x), builtin, custom_file, custom) for f, x in zip(folders, input_xmls)]
    if n_cpu > 1 and len(jobs) > 1:
        with concurrent.futures.ProcessPoolExecutor(max_workers=min(n_cpu, len(jobs))) as pool:
            try:
                rows = list(pool.map(_metrics_for_folder, jobs))
            except BaseException:  # interrupted (SIGTERM, Ctrl-C): skip the rest
                pool.shutdown(wait=False, cancel_futures=True)
                raise
    else:
        rows = [_metrics_for_folder(job) for job in jobs]
    df = pd.DataFrame(rows, index=range(len(jobs)), dtype=float)
    missing = [c for c in columns if c not in df.columns]
    if missing and any(rows):
        logger.warning("Metric plugin returned no column(s) %s; treating as NaN", missing)
    for c in missing:
        df[c] = np.nan
    df = df[sorted(df.columns)]
    df[INPUT_FOLDER] = [Path(f).name for f in folders]
    return df


def validate_against_plugins(spec: RunSpec) -> list[str]:
    """Check parameter keys against the template and metric names against the plugins.

    Checks whose plugin function is not implemented yet are skipped.
    """
    problems: list[str] = []
    template = spec.resolve(spec.template_path)
    if template is not None and template.is_file():
        try:
            keys = {d.ref.key for d in xml_template.detect_parameters(template)}
            for p in spec.parameters:
                if p.key not in keys:
                    problems.append(f"{p.label}: key {p.key!r} is not in the template.")
        except NotImplementedError:
            pass
        except Exception as exc:
            problems.append(f"Cannot read template {template}: {exc}")
    if template is not None and template.is_file():
        try:
            constraints = order.template_order_constraints(spec.parameters, template)
            problems += order.order_problems(spec.parameters, constraints)[0]
        except Exception as exc:  # the template problem is already reported above
            logger.debug("Skipping UNIFORM order check: %s", exc)
    builtin, custom = metric_requests(spec.metrics)
    if builtin:
        try:
            known = {m.name for m in metrics_plugin.builtin_metrics()}
            problems += [f"Unknown built-in metric {b!r}." for b in builtin if b not in known]
        except NotImplementedError:
            pass
    custom_file = spec.resolve(spec.custom_metrics_file)
    if custom and custom_file is not None and custom_file.is_file():
        try:
            known = set(metrics_plugin.load_custom_metrics(custom_file))
            problems += [
                f"Custom metric {c!r} is not defined in {custom_file.name}."
                for c in custom
                if c not in known
            ]
        except NotImplementedError:
            pass
        except ValueError as exc:
            problems.append(f"Custom metrics file: {exc}")
    return problems
