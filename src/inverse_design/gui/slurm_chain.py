"""Run a calibration over several Slurm nodes, one generation at a time, unattended.

``sbatch slurm_run.sh`` starts a chain of jobs. Each *step* job (``run.sh --slurm-step``)

1. computes the metrics and random-forest weights of the generation whose simulations
   finished and writes the next generation's ARCADE inputs (``run.sh --prepare-only``);
2. splits that generation's missing simulations over ``ClusterSettings.n_nodes`` node
   jobs of ``n_cpu`` CPUs (one Slurm array, ``slurm_array.sh``), writing the split to
   ``<output_dir>/iter_<g>/node_plan.json``;
3. submits the array and the next step job, which starts when the array has ended.

After the last generation the step writes the final results and submits nothing. A
generation whose simulations are still missing after :data:`MAX_ROUNDS` arrays stops the
chain with ``state: failed`` in ``run_status.txt``.

    python -m inverse_design.gui.slurm_chain node <run_spec.json> --generation G --node K

runs node K's share of generation G (what ``slurm_array.sh`` calls).
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Callable, Optional, Sequence

from inverse_design.gui import _runner_core as core
from inverse_design.gui._runner_core import GuiRunLayout, PrepareOnlyStop
from inverse_design.gui.export import SLURM_ARRAY_FILENAME, SLURM_RUN_FILENAME
from inverse_design.gui.spec import SPEC_FILENAME, RunSpec, load_spec
from inverse_design.rf.shard_support import sim_is_complete

NODE_PLAN_JSON = "node_plan.json"
# Arrays per generation before the chain gives up on simulations that keep failing.
MAX_ROUNDS = 3

Sbatch = Callable[[Sequence[str], Path], str]


def split_over_nodes(indices: Sequence[int], n_nodes: int, cpus_per_node: int) -> list[list[int]]:
    """Deal ``indices`` round-robin over at most ``n_nodes`` nodes.

    Fewer nodes are used when there is too little work to give each of them a full set
    of ``cpus_per_node`` simulations: a node with idle CPUs only waits in the queue.
    """
    values = sorted(int(i) for i in indices)
    if not values:
        return []
    needed = -(-len(values) // max(1, int(cpus_per_node)))
    k = max(1, min(int(n_nodes), needed))
    return [values[j::k] for j in range(k)]


def plan_path(layout: GuiRunLayout, generation: int) -> Path:
    return layout.iter_out(generation) / NODE_PLAN_JSON


def _sbatch(args: Sequence[str], run_dir: Path) -> str:
    """Submit with ``sbatch --parsable`` from ``run_dir``; return the job id."""
    sbatch = shutil.which("sbatch")
    if sbatch is None:
        raise RuntimeError("sbatch not found: the multi-node run needs Slurm")
    out = subprocess.run(
        [sbatch, "--parsable", *args],
        cwd=run_dir,
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    if out.returncode != 0:
        raise RuntimeError(f"sbatch {' '.join(args)} failed: {out.stderr.strip()}")
    return out.stdout.strip().split(";")[0]


def submit_generation(
    spec: RunSpec, stop: PrepareOnlyStop, *, sbatch: Optional[Sbatch] = None
) -> str:
    """Submit the node array for ``stop``'s generation and the step job after it.

    Returns the line written to ``run_status.txt``. Raises RuntimeError when the
    generation has had :data:`MAX_ROUNDS` arrays already.
    """
    sbatch = sbatch or _sbatch
    layout = GuiRunLayout.from_spec(spec)
    g = stop.generation
    run_dir = Path(spec.base_dir) if spec.base_dir is not None else Path.cwd()
    path = plan_path(layout, g)
    rounds = json.loads(path.read_text()).get("round", 0) if path.is_file() else 0
    if rounds >= MAX_ROUNDS:
        raise RuntimeError(
            f"iter_{g}: {stop.pending} simulations are still missing after {rounds} rounds "
            f"of node jobs; see slurm_logs/ded_node_*.out and "
            f"{layout.output_root / 'simulation_run.log'}"
        )
    n_cpu = spec.hyperparameters.n_cpu
    nodes = split_over_nodes(stop.missing, spec.cluster.n_nodes(n_cpu), n_cpu)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps({"generation": g, "round": rounds + 1, "nodes": nodes}, indent=1))
    tmp.replace(path)
    array_id = sbatch(
        [f"--array=0-{len(nodes) - 1}", SLURM_ARRAY_FILENAME, str(g)],
        run_dir,
    )
    step_id = sbatch([f"--dependency=afterany:{array_id}", SLURM_RUN_FILENAME], run_dir)
    return (
        f"iter_{g}: {stop.pending} simulations on {len(nodes)} nodes x {n_cpu} CPUs "
        f"(job {array_id}); the next step (job {step_id}) starts when they end"
    )


def run_node(spec_path: Path, generation: int, node: int, n_cpu: Optional[int] = None) -> int:
    """Run node ``node``'s share of ``generation``; return how many simulations ran."""
    spec = load_spec(spec_path)
    layout = GuiRunLayout.from_spec(spec)
    path = plan_path(layout, generation)
    if not path.is_file():
        raise FileNotFoundError(f"{path} does not exist; submit the run with sbatch slurm_run.sh")
    shares = json.loads(path.read_text())["nodes"]
    if not 0 <= node < len(shares):
        raise ValueError(f"node {node} is not in {path} ({len(shares)} nodes)")
    todo = []
    for i in shares[node]:
        sim_dir = layout.sim_dir(generation, i)
        if sim_is_complete(sim_dir, layout.input_xml(generation, i)):
            continue
        if sim_dir.exists():  # partial output of an earlier, interrupted job
            shutil.rmtree(sim_dir)
        core.metrics_cache_path(sim_dir).unlink(missing_ok=True)
        todo.append(i)
    cpus = n_cpu or spec.hyperparameters.n_cpu
    if todo:
        core.simulate_particles(
            layout.iter_in(generation) / "inputs",
            layout.iter_out(generation),
            spec.resolve(spec.jar_path),
            todo,
            cpus,
            java_xmx=spec.java_xmx,
        )
    # This node's CPUs compute its simulations' metrics now; the step job only reads them.
    builtin, custom = core.metric_requests(spec.metrics)
    missing = [
        i
        for i in shares[node]
        if not core.metrics_cache_path(layout.sim_dir(generation, i)).is_file()
    ]
    try:
        core.cache_metrics(
            [layout.sim_dir(generation, i) for i in missing],
            [layout.input_xml(generation, i) for i in missing],
            builtin,
            spec.resolve(spec.custom_metrics_file),
            custom,
            cpus,
        )
    except RuntimeError as exc:  # a metric setup error: the step job reports it
        print(f"warning: metrics not cached: {exc}", file=sys.stderr)
    return len(todo)


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(
        prog="python -m inverse_design.gui.slurm_chain",
        description="Run one node's share of a generation (called by slurm_array.sh).",
    )
    sub = p.add_subparsers(dest="command", required=True)
    node = sub.add_parser("node", help="simulate this node's share of a generation")
    node.add_argument("spec", type=Path, help=f"path to {SPEC_FILENAME} (or its run directory)")
    node.add_argument("--generation", type=int, required=True)
    node.add_argument("--node", type=int, required=True, help="the Slurm array task id")
    node.add_argument("--n-cpu", type=int, default=None, help="simulations at a time")
    args = p.parse_args(argv)
    spec_path = args.spec / SPEC_FILENAME if args.spec.is_dir() else args.spec
    try:
        ran = run_node(spec_path, args.generation, args.node, args.n_cpu)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(f"iter_{args.generation} node {args.node}: {ran} simulations run")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
