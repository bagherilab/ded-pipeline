# A discovery of emergent drivers pipeline uncovers parameter hierarchies in spatiotemporal agent-based tumor models

**Po-Hao Chiu¹, Jacob I. Evarts², Jason Y. Cain¹, Neda Bagheri¹⋅²**
¹ Department of Chemical Engineering, ² Department of Biology, University of Washington, Seattle, WA, USA

<p align="center">
  <a href="https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1014995"><img src="https://img.shields.io/badge/Paper-PLOS%20Comput%20Biol-2F5597.svg" alt="Paper"></a>
  <a href="https://doi.org/10.5281/zenodo.19963225"><img src="https://zenodo.org/badge/DOI/10.5281/zenodo.19963225.svg" alt="Data DOI"></a>
  <a href="https://github.com/bagherilab/ded-pipeline/actions/workflows/ci.yml"><img src="https://github.com/bagherilab/ded-pipeline/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://codecov.io/gh/bagherilab/ded-pipeline"><img src="https://codecov.io/gh/bagherilab/ded-pipeline/graph/badge.svg" alt="Coverage"></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/python-3.11%2B-blue.svg" alt="Python 3.11+"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-green.svg" alt="MIT license"></a>
</p>

---

The discovery of emergent drivers (DED) pipeline finds the parameter
combinations of a spatiotemporal agent-based model (ABM) that reproduce target
emergent behaviors, and ranks how strongly each parameter drives them. It couples
approximate Bayesian computation with sequential Monte Carlo and distributed
random forests: each generation samples parameter sets, simulates them, weights
them by how well their summary metrics fit the targets, and perturbs them into
the next generation. Mutual information (MI) analysis compares parameter–output
dependence among the fitted regions, and parameter-space reduction removes
redundant parameters without degrading the fit. This repository holds the
pipeline, a desktop GUI that sets up calibrations of the
[ARCADE](https://github.com/bagherilab/ARCADE) tumor ABM for a Slurm cluster,
and the scripts behind the paper's figures. The paper cites this repository by
its former name, `bagherilab/inverse-design`; that URL redirects here. The
Python package keeps the name `inverse_design`.

<p align="center">
  <img src="docs/img/ded_pipeline_fig1.png" alt="DED pipeline: generate parameters and simulate, build a distributed random forest and update weights, reduce the parameter space" width="85%">
</p>
<p align="center"><sub>Fig 1 of the paper (CC BY 4.0): (1) generate parameters and simulate, (2) build a distributed random forest on the target metrics and update the particle weights, (3) reduce the parameter space.</sub></p>

## News

- **2026-12**: a desktop GUI sets up ARCADE calibrations and exports run directories that run unchanged on a Slurm cluster.
- **2026-11-25**: the paper is published in [*PLOS Computational Biology*](https://doi.org/10.1371/journal.pcbi.1014995).

## Contents

- [Workflow at a glance](#workflow-at-a-glance)
- [Installation](#installation)
- [Example: set up an ARCADE calibration in the GUI](#example-set-up-an-arcade-calibration-in-the-gui)
- [Run on a Slurm cluster](#run-on-a-slurm-cluster)
- [Command-line pipeline](#command-line-pipeline)
- [Reproduce the paper](#reproduce-the-paper)
- [Repository layout](#repository-layout)
- [Citation](#citation)
- [License](#license)

## Workflow at a glance

Calibrating ARCADE with the GUI takes nine steps: steps 1–4 on your computer,
steps 5–8 on a Slurm cluster, step 9 back on your computer.

1. **Install** the package and download the ARCADE JAR on your computer
   ([Installation](#installation)).
2. **Pick** an ARCADE XML template, the model setup every simulation starts from
   (the paper's templates are in `src/inverse_design/sample_inputs/`).
3. **Open** the GUI (`poetry run python -m inverse_design.gui`): select the
   template and the JAR, tick the parameters to perturb and set their prior
   ranges, choose the target metrics and their values, and set the number of
   particles and generations
   ([Example](#example-set-up-an-arcade-calibration-in-the-gui)).
4. **Export** the run directory: the template, a copy of the JAR, the run
   specification and the Slurm scripts in one folder.
5. **Install** the package on the cluster (once per cluster;
   [Run on a Slurm cluster](#run-on-a-slurm-cluster)).
6. **Copy** the run directory to the cluster and **check** it with
   `source env.sh && bash run.sh --dry-run`.
7. **Submit** `sbatch slurm_run.sh`. One job runs every generation, from gen 0 to
   the last, without further input; resubmit only if the job hits its time
   limit, and it resumes where it stopped.
8. **Collect** `final_candidates.csv`, `final_particles.csv` and
   `final_summary.png` from `arcade_outputs/` once `run_status.txt` says
   `finished`.
9. **Choose** a parameter set from `final_candidates.csv`. The last generation
   usually holds several separate regions of parameter space that fit the
   targets about equally well (equifinality). As in the paper, the run locates
   the particle-density maxima of the last generation and lists one particle per
   maximum, with its parameters and metrics; candidate 1 sits at the highest
   density and is the default choice, and the other rows are alternatives
   ([details](docs/cluster.md#results)).

## Installation

Python 3.11 or newer and [Poetry](https://python-poetry.org/); Java 17 or newer to
run ARCADE.

```bash
git clone https://github.com/bagherilab/ded-pipeline.git
cd ded-pipeline
poetry install            # includes the GUI (PySide6)
poetry run pytest -q      # optional check
```

### ARCADE JAR

The ARCADE JAR is not in the repository. Every simulation in the paper used the
build archived in v1.0 of the Zenodo record
([10.5281/zenodo.19963226](https://doi.org/10.5281/zenodo.19963226)):

```bash
curl -L -o inverse_design_paper_v1.0.tar.gz \
    "https://zenodo.org/records/19963226/files/inverse_design_paper_v1.0.tar.gz?download=1"
tar -xzf inverse_design_paper_v1.0.tar.gz --strip-components=1 \
    -C src/inverse_design inverse_design_paper_v1.0/models/arcade-logging-necrotic.jar
java -Djava.awt.headless=true -cp src/inverse_design/models/arcade-logging-necrotic.jar \
    arcade.core.ARCADE --help
```

ARCADE source: <https://github.com/bagherilab/ARCADE>.

## Example: set up an ARCADE calibration in the GUI

The GUI turns an ARCADE XML template into a self-contained run directory, without
editing JSON or Python. It does not run ARCADE: a calibration is thousands of
simulations, which run on a cluster.

```bash
poetry run python -m inverse_design.gui
# or start with the paper's template loaded:
poetry run python -m inverse_design.gui src/inverse_design/sample_inputs/sample_combined_v3.xml
```

**1. Template and parameters.** Pick the XML template and the ARCADE JAR, tick
the parameters to perturb and set their uniform prior ranges; the rest keep their
template values.

![Screen 1: ARCADE template and parameters](docs/img/gui_screen1.png)

**2. Target metrics.** Tick built-in metrics (doubling time, colony growth,
symmetry, ...) or write your own in `custom_metrics.py`, and enter a target for
each.

![Screen 2: target metrics](docs/img/gui_screen2.png)

**3. DED settings and export.** Set particles, generations and random-forest
settings, optionally the Slurm fields, then *Export run directory* and *Dry run*.

![Screen 3: DED settings and export](docs/img/gui_screen3.png)

The run directory holds `run_spec.json`, `template.xml`, a copy of the JAR,
`run.sh`, `env.sh`, `slurm_run.sh`, `slurm_array.sh` and a `README.txt`. When the
run ends, `arcade_outputs/final_particles.csv` holds the last generation's
particles with their random-forest weights, `final_candidates.csv` one
representative particle per particle-density maximum, and `final_summary.png`
weighted histograms. The sampler omits the proposal-density correction, so the weights
are not calibrated posterior probabilities. The targets in the screenshots are
illustrative.

Every field, the rules for custom metrics, and the files each step writes:
[docs/gui.md](docs/gui.md).

## Run on a Slurm cluster

![Data flow: the GUI exports a run directory, run.sh loops over generations on the cluster, the results are copied back](docs/img/ded_data_flow.png)

You copy the run directory to the cluster with your own `rsync`/`ssh` login;
every generation then runs there. The GUI has no network code. In short, on UW
Hyak:

```bash
# once: clone and install the package inside a short compute job
mkdir -p /gscratch/<group>/<user>/runs && cd /gscratch/<group>/<user> && git clone https://github.com/bagherilab/ded-pipeline.git
srun -A <group> -p compute -c 4 --mem=8G --time=01:00:00 --pty bash
module load conda coenv/jdk/17.0.8
conda create -y -p $PWD/ded_env python=3.11 && conda activate $PWD/ded_env
pip install -e ./ded-pipeline && exit

# per calibration: copy from your computer (runs/ must already exist), then on the cluster
rsync -av ~/runs/my_calibration/ <user>@klone.hyak.uw.edu:/gscratch/<group>/<user>/runs/my_calibration/
cd /gscratch/<group>/<user>/runs/my_calibration
source env.sh && bash run.sh --dry-run    # ends with "OK: the setup is runnable."
sbatch slurm_run.sh                       # mode A: one job runs every generation
cat arcade_outputs/run_status.txt         # running / waiting / finished / stopped / failed
```

Mode B spreads each generation over a Slurm array (`run.sh --prepare-only`, then
the `sbatch` lines it prints). Both modes resume after a time limit or `scancel`.
Step-by-step commands, the Slurm fields, mode B, and how to tell whether a run
finished or failed: [docs/cluster.md](docs/cluster.md).

## Command-line pipeline

The paper's runs used the pipeline directly: the SIR example, ARCADE input
generation, simulation, and calibration from a JSON config.

```bash
poetry run python -m inverse_design.rf.abc_smc_rf_sir      # SIR calibration
cd src/inverse_design && poetry run python -m inverse_design.rf.arcade_example \
    --config ../../configs/examples/arcade_quick_test.json --target ../../configs/target.json
```

Arguments, hyperparameters, and outputs: [docs/cli.md](docs/cli.md).

## Reproduce the paper

The particle sets, summary metrics and analysis tables are archived on Zenodo
(v1.2, [10.5281/zenodo.23031991](https://doi.org/10.5281/zenodo.23031991),
about 1.1 GB). Fig 2, Fig 4 and several Supporting Information items regenerate
from the archive in under a minute each, without running ARCADE:
[docs/reproduce_paper.md](docs/reproduce_paper.md).

## Repository layout

| Path | Contents |
|---|---|
| `src/inverse_design/rf/` | the calibration loop for ARCADE and SIR (`abc_smc_rf_*.py`) |
| `src/inverse_design/gui/` | the GUI, run-directory export, and the `run.sh` driver |
| `src/inverse_design/analyze/` | ARCADE summary metrics, MI, Sobol sensitivity, parameter-space reduction |
| `src/inverse_design/models/sir/` | the SIR model |
| `src/inverse_design/vis/`, `figures/` | plotting for the paper's figures |
| `src/inverse_design/sample_inputs/` | ARCADE XML templates used in the paper |
| `configs/` | calibration configs and targets |
| `scripts/` | figure scripts (Fig 2, S5 Fig, S7 Fig) |
| `paper/plos_revision/` | revision analysis scripts and Slurm drivers |
| `docs/` | the guides linked above |

Development checks (as in CI): `poetry install --with dev`, then
`poetry run pytest`, `poetry run ruff check src tests` and
`poetry run pylint src/inverse_design --fail-under=8.0`.

## Citation

If you use this code or data, please cite:

> Chiu P-H, Evarts JI, Cain JY, Bagheri N (2026) A discovery of emergent drivers pipeline uncovers parameter hierarchies in spatiotemporal agent-based tumor models. *PLoS Comput Biol* 22(11): e1014995. <https://doi.org/10.1371/journal.pcbi.1014995>

```bibtex
@article{chiu2026ded,
  title   = {A discovery of emergent drivers pipeline uncovers parameter hierarchies in spatiotemporal agent-based tumor models},
  author  = {Chiu, Po-Hao and Evarts, Jacob I. and Cain, Jason Y. and Bagheri, Neda},
  journal = {PLOS Computational Biology},
  year    = {2026},
  volume  = {22},
  number  = {11},
  pages   = {e1014995},
  doi     = {10.1371/journal.pcbi.1014995}
}
```

Data and code archive: Zenodo,
[10.5281/zenodo.19963225](https://doi.org/10.5281/zenodo.19963225) (all versions).

## License

MIT; see [LICENSE](LICENSE). ARCADE is licensed separately; see
[bagherilab/ARCADE](https://github.com/bagherilab/ARCADE).
