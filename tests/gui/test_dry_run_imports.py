"""``run.sh --dry-run`` must not import the heavy scientific stack.

On a cluster login node every imported file is a slow network-filesystem read: with
pandas, scipy and scikit-learn loaded, the dry run took about three minutes on Hyak.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from inverse_design.gui import export
from inverse_design.gui.spec import (
    Hyperparameters,
    MetricSpec,
    ParameterSpec,
    RunPaths,
    SimulationSettings,
)

SAMPLE = (
    Path(__file__).resolve().parents[2] / "src/inverse_design/sample_inputs/sample_combined_v3.xml"
)
HEAVY = ("pandas", "scipy", "sklearn", "matplotlib", "seaborn", "inverse_design.gui._sampler")

PROBE = """
import json, sys
from inverse_design.gui import run
code = run.main([sys.argv[1], "--dry-run"])
loaded = sorted({m for m in sys.modules for h in json.loads(sys.argv[2])
                 if m == h or m.startswith(h + ".")})
print(json.dumps({"code": code, "loaded": loaded}))
"""


def _export(tmp_path: Path) -> Path:
    (tmp_path / "arcade.jar").write_bytes(b"")  # exists, so the plugin checks run too
    spec = export.build_spec(
        template_path=SAMPLE,
        jar_path=tmp_path / "arcade.jar",
        simulation=SimulationSettings(
            seeds=1, ticks=2880, interval=720, radius=8, margin=2, seed_start=0
        ),
        parameters=[
            ParameterSpec(
                "population:cancerous:CELL_VOLUME.MU", "CELL_VOLUME_MU", 2250.0, 1125.0, 3375.0
            )
        ],
        metrics=[MetricSpec("n_cells", "builtin", 100.0)],
        hyperparameters=Hyperparameters(n_particles=16, n_generations=2),
        paths=RunPaths("in", "out"),
    )
    return export.export_run(spec, tmp_path / "run", SAMPLE)


def test_dry_run_loads_no_heavy_modules(tmp_path):
    spec_path = _export(tmp_path)
    out = subprocess.run(
        [sys.executable, "-c", PROBE, str(spec_path), json.dumps(HEAVY)],
        capture_output=True,
        text=True,
        check=True,
        timeout=300,
    )
    result = json.loads(out.stdout.strip().splitlines()[-1])
    assert result["code"] in (0, 2)  # 2 when this machine has no Java: still a dry run
    assert result["loaded"] == []


STEP_PROBE = """
import json, sys
from inverse_design.gui import run
code = run.main([sys.argv[1], "--prepare-only", "-q"])
loaded = sorted({m for m in sys.modules for h in json.loads(sys.argv[2])
                 if m == h or m.startswith(h + ".")})
print(json.dumps({"code": code, "loaded": loaded}))
"""
# Plotting and the paper's analysis code: a Slurm step job needs none of them until the
# last generation's summary figure, and each costs seconds to minutes on a cluster file system.
STEP_UNNEEDED = (
    "matplotlib",
    "seaborn",
    "networkx",
    "inverse_design.rf.arcade_example",
    "inverse_design.analyze.simplify_model",
    "inverse_design.analyze.lr_predictor",
)


def test_step_job_imports_no_plotting_or_analysis_modules(tmp_path):
    spec_path = _export(tmp_path)
    out = subprocess.run(
        [sys.executable, "-c", STEP_PROBE, str(spec_path), json.dumps(STEP_UNNEEDED)],
        capture_output=True,
        text=True,
        check=True,
        timeout=300,
    )
    result = json.loads(out.stdout.strip().splitlines()[-1])
    assert result["code"] == 0, out.stderr[-2000:]
    assert result["loaded"] == []
