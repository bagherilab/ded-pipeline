"""Run ONE ARCADE simulation of an exported GUI run (one Slurm array task).

    python -m inverse_design.gui.run_one <run_dir>/run_spec.json --generation G --index I

Runs ``<input_dir>/iter_G/inputs/input_I.xml`` into ``<output_dir>/iter_G/inputs/input_I/``,
the folder ``run.sh`` reads, and skips it when that simulation already finished. Used by the
exported ``slurm_array.sh`` together with ``run.sh --prepare-only``.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Optional, Sequence

from inverse_design.gui._runner_core import GuiRunLayout, find_java
from inverse_design.gui.spec import SPEC_FILENAME, load_spec
from inverse_design.rf.shard_support import sim_is_complete


def run_one(spec_path: Path, generation: int, index: int) -> str:
    """Run (or skip) one simulation; return "done" or "skipped". Raises on a setup error."""
    spec = load_spec(spec_path)
    layout = GuiRunLayout.from_spec(spec)
    xml = layout.input_xml(generation, index)
    if not xml.is_file():
        raise FileNotFoundError(
            f"{xml} does not exist; run 'run.sh --prepare-only' for generation {generation} first."
        )
    sim_dir = layout.sim_dir(generation, index)
    if sim_is_complete(sim_dir, xml):
        return "skipped"
    if find_java() is None:
        raise RuntimeError("Java was not found on PATH; ARCADE needs Java 17 or newer.")
    jar = spec.resolve(spec.jar_path)
    if jar is None or not jar.is_file():
        raise FileNotFoundError(f"ARCADE JAR not found: {jar}")
    if sim_dir.exists():  # partial output of an earlier, interrupted task
        shutil.rmtree(sim_dir)

    from inverse_design.examples.run_simulations import run_single_simulation

    run_single_simulation(xml, layout.iter_out(generation), str(jar))
    return "done"


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(
        prog="python -m inverse_design.gui.run_one",
        description="Run one ARCADE simulation of an exported GUI run (one array task).",
    )
    p.add_argument("spec", type=Path, help=f"path to {SPEC_FILENAME} (or its run directory)")
    p.add_argument("--generation", type=int, required=True, help="generation G (iter_G)")
    p.add_argument("--index", type=int, required=True, help="input number I (input_I.xml)")
    args = p.parse_args(argv)
    spec_path = args.spec / SPEC_FILENAME if args.spec.is_dir() else args.spec
    try:
        status = run_one(spec_path, args.generation, args.index)
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except subprocess.CalledProcessError as exc:
        print(f"error: ARCADE failed for input_{args.index}:\n{exc.stderr}", file=sys.stderr)
        return 1
    print(f"iter_{args.generation}/input_{args.index}: {status}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
