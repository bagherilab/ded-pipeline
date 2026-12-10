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
- [Example: one calibration from start to finish](#example-one-calibration-from-start-to-finish)
- [Run on a Slurm cluster](#run-on-a-slurm-cluster)
- [Command-line pipeline](#command-line-pipeline)
- [Reproduce the paper](#reproduce-the-paper)
- [Repository layout](#repository-layout)
- [Citation](#citation)
- [License](#license)

## Workflow at a glance

[![80-second walkthrough of the worked example: inputs, GUI, the run folder, cluster run, generations converging, the output files, final candidates against the targets](docs/img/ded_demo.gif)](docs/img/ded_demo.mp4)

*The [worked example](#example-one-calibration-from-start-to-finish) in 80
seconds (click for the sharper MP4).*

Calibrating ARCADE with the GUI takes nine steps in three places. Only the run
directory (step 4) goes to the cluster, and only the three result files (step 8)
come back.

**On your computer: set up (steps 1–4)**

1. **Install** the package and download the ARCADE JAR
   ([Installation](#installation)).
2. **Pick** an ARCADE XML template, the model setup every simulation starts from
   (the paper's templates are in `src/inverse_design/sample_inputs/`; the worked
   example uses `src/inverse_design/sample_inputs/sample_combined_v3.xml`).
3. **Open** the GUI (`poetry run python -m inverse_design.gui`): select the
   template and the JAR, tick the parameters to perturb and set their prior
   ranges, choose the target metrics and their values, and set the number of
   particles and generations
   ([Example](#example-one-calibration-from-start-to-finish)).
4. **Export** the run directory: the template, a copy of the JAR, the run
   specification and the Slurm scripts in one folder.

**On the Slurm cluster: run (steps 5–8)**

5. **Install** the package on the cluster (once per cluster;
   [Run on a Slurm cluster](#run-on-a-slurm-cluster)). Members of the Hyak
   account `cheme` skip this step: they use the lab's shared environment.
6. **Copy** the run directory to the cluster and **check** it with
   `source env.sh && bash run.sh --dry-run`.
7. **Submit** `sbatch slurm_run.sh`. Each generation runs on several nodes at
   once (*Total CPUs at once* in nodes of *CPUs per node*), and the jobs submit
   each other from gen 0 to the last without further input. If the chain stops
   (time limit, `scancel`), submit it again: it resumes where it stopped.
8. **Collect** `final_candidates.csv`, `final_particles.csv` and
   `final_summary.png` from `arcade_outputs/` once `run_status.txt` says
   `finished`.

**Back on your computer: choose (step 9)**

9. **Choose** a parameter set from `final_candidates.csv`. The last generation
   usually holds several separate regions of parameter space that fit the
   targets about equally well (equifinality). As in the paper, the run locates
   the particle-density maxima of the last generation and lists one particle per
   maximum, with its parameters and metrics; candidate 1 sits at the highest
   density and is the default choice, and the other rows are alternatives
   ([details](docs/cluster.md#results)).

## Installation

Python 3.11 or newer and [Poetry](https://python-poetry.org/); Java 11 or newer to
run ARCADE (the paper's runs used Java 17).

```bash
git clone https://github.com/bagherilab/ded-pipeline.git
cd ded-pipeline
python3 --version         # 3.11 or newer? If not, see below
poetry install --all-extras   # GUI, paper analyses, S3; required before the GUI starts
poetry run pytest -q      # optional check
```

If `python3` is older than 3.11, `poetry install` (and any `poetry run`) stops with
`Current Python version (3.10...) is not allowed by the project` (sometimes with a
dependency-solver error about `pillow` instead). A newer Python is often installed
next to it; list them and pick any version from 3.11 to 3.14:

```bash
ls /usr/bin/python3.1* ~/.pyenv/versions 2>/dev/null
```

Create the project's environment with that Python; Poetry keeps it in `.venv` and
uses it:

```bash
rm -rf .venv && python3.12 -m venv .venv    # or python3.11, python3.13, python3.14
poetry install --all-extras
```

If none is installed, install one first, for example `sudo apt install python3.12`
on Ubuntu (older releases need the deadsnakes PPA), `pyenv install 3.12`, or
`conda create -n ded python=3.12`.

### ARCADE JAR

The ARCADE JAR is not in the repository. Every simulation in the paper used the
build archived in v1.0 of the Zenodo record
([10.5281/zenodo.19963226](https://doi.org/10.5281/zenodo.19963226)):

```bash
curl -fL -o inverse_design_paper_v1.0.tar.gz \
    "https://zenodo.org/records/19963226/files/inverse_design_paper_v1.0.tar.gz?download=1"
tar -xzf inverse_design_paper_v1.0.tar.gz --strip-components=1 \
    -C src/inverse_design inverse_design_paper_v1.0/models/arcade-logging-necrotic.jar
sha256sum src/inverse_design/models/arcade-logging-necrotic.jar   # macOS: shasum -a 256
java -Djava.awt.headless=true -cp src/inverse_design/models/arcade-logging-necrotic.jar \
    arcade.core.ARCADE --help
```

The checksum is
`3ee991cc9eadea59d4af52d0489bf4c388ccb2828f944e37a4b6e65a3a7a859f`. If `curl`
fails with `403`, Zenodo has blocked your network (its page says "unusual traffic
from your network"); a browser on the same network is usually blocked too. Download
the same JAR from this repository's
[release `arcade-jar-v1.0`](https://github.com/bagherilab/ded-pipeline/releases/tag/arcade-jar-v1.0)
instead, then run the same checksum and `--help` check:

```bash
curl -fL -o src/inverse_design/models/arcade-logging-necrotic.jar \
    https://github.com/bagherilab/ded-pipeline/releases/download/arcade-jar-v1.0/arcade-logging-necrotic.jar
```

Java 8 or older stops with `UnsupportedClassVersionError`: the JAR needs Java 11
or newer.

ARCADE source: <https://github.com/bagherilab/ARCADE>.

## Example: one calibration from start to finish

A worked example with known generating parameters, run on UW Hyak. The target
metrics are the medians of simulations at the sample template's own values of
three parameters (the generating values); the calibration does not see those
values and has to find them again. Each part
below matches one place of the [workflow](#workflow-at-a-glance); the video above
shows the same run.

| | |
|---|---|
| Input | `sample_combined_v3.xml`, the ARCADE JAR |
| Parameters (prior range; generating value) | `SYNTHESIS_DURATION_MU` (400–900; 637), `CELL_VOLUME_MU` (1500–3000; 2250), `MIGRATORY_THRESHOLD_MU` (2–20; 10) |
| Targets | `doub_time` 43.2 h, `colony_growth` 28.4 µm/day, `symmetry` 0.90 |
| DED settings | 128 particles x 5 generations, 3 seeds per particle, 7-day simulations: 1,920 ARCADE runs |
| Output | `final_candidates.csv`, `final_particles.csv`, `final_summary.png` |

### Steps 1–4 on your computer: set up in the GUI

The GUI turns an ARCADE XML template into a self-contained run directory, without
editing JSON or Python. It does not run ARCADE: a calibration is thousands of
simulations, which run on a cluster.

```bash
poetry run python -m inverse_design.gui
# or start with the paper's template loaded:
poetry run python -m inverse_design.gui src/inverse_design/sample_inputs/sample_combined_v3.xml
```

**Screen 1: template and parameters.** Pick the XML template
(`src/inverse_design/sample_inputs/sample_combined_v3.xml`) and the ARCADE JAR
(`src/inverse_design/models/arcade-logging-necrotic.jar`, from
[Installation](#arcade-jar)),
set 3 seeds per particle (unfold *ARCADE simulation settings*), tick the
parameters to perturb and set their uniform prior ranges in the white *Min*/*Max*
cells (the list is alphabetical, a click on a column title sorts it; the filter
`_MU` shows the 14 mean parameters, of which the example ticks `CELL_VOLUME_MU`,
`MIGRATORY_THRESHOLD_MU` and `SYNTHESIS_DURATION_MU`); the rest keep their
template values. Fields marked `*` are required; folded *(optional)* sections
show their defaults in one line.

![Screen 1: ARCADE template and parameters](docs/img/gui_screen1.png)

**Screen 2: target metrics.** Tick built-in metrics (doubling time, colony
growth, symmetry, ...) under *Fit*, or write your own in `custom_metrics.py`
(*Custom metrics*), and enter a target for each in the cell that turns white. A custom metric can call analysis code you already have: it gets
the raw ARCADE file paths, and the modules you add under *Analysis code* are copied
into the run directory ([docs/gui.md](docs/gui.md#screen-2--target-metrics)).

![Screen 2: target metrics](docs/img/gui_screen2.png)

**Screen 3: DED settings and export.** Choose the run directory and *Run on:
Slurm cluster* (*This computer* hides the Slurm fields). Fill in *Account* (your
Slurm account `<group>`; on Hyak, `hyakalloc` lists it and its free CPUs) and
*Cluster folder* (your folder `<user>` under `/gscratch/<group>/`, often your
NetID). Unfold *Resources* for *CPUs per node* (32 on Hyak) and *Total CPUs at
once* (how many CPUs a generation uses; 128 = 4 nodes of 32), and *DED settings*
for particles and generations.
*Environment setup* then reads `conda activate /gscratch/<group>/<user>/ded_env`,
the environment you create in step 5; with *Account* `cheme` it reads the lab's
shared environment, `conda activate /gscratch/cheme/chiu/ded_env`, instead. Then
*Export run directory* and *Dry run*.

![Screen 3: DED settings and export](docs/img/gui_screen3.png)

The run directory holds `run_spec.json`, `template.xml`, a copy of the JAR,
`run.sh`, `env.sh`, `slurm_run.sh`, `slurm_array.sh`, `slurm_one_node.sh`, a
`README.txt` and, if you
use custom metrics, `custom_metrics.py` and your analysis code. Every field, the rules for custom
metrics, and the files each step writes: [docs/gui.md](docs/gui.md).

### Steps 5–8 on the cluster: run

**Members of `cheme`: skip this install.** The lab's shared environment,
`/gscratch/cheme/chiu/ded_env` (installed and packed as below, readable by the
`cheme` group), is what *Environment setup* activates for *Account* `cheme`.
That is the only difference: everyone copies, checks, submits and collects the
same way. Other Hyak accounts and other clusters install their own:

Once per cluster, install the package in a Python environment on `/gscratch`,
which every compute node sees. Install it inside a short compute job, not on the
login node (15–35 minutes, most of it `pack_env`, which packs the environment
into one file so each job starts in seconds; replace `<group>` and `<user>` as in
Screen 3).
`srun` opens a shell on a compute node: wait for its prompt before you paste the
lines after it, rather than pasting the block at once.

```bash
mkdir -p /gscratch/<group>/<user>/runs && cd /gscratch/<group>/<user>
git clone https://github.com/bagherilab/ded-pipeline.git
srun -A <group> -p compute -c 4 --mem=8G --time=01:00:00 --pty bash
# now on the compute node:
module load conda openjdk/23.0.1
conda create -y -p $PWD/ded_env python=3.11 && conda activate $PWD/ded_env
python -m pip install -e ./ded-pipeline
python -c "import inverse_design" && echo "installed"   # must print: installed
python -m inverse_design.gui.pack_env   # faster job starts (5-25 min, once)
exit
```

`env.sh` in the run directory activates this environment (the GUI's
*Environment setup*). Then, for each calibration, copy the folder up, check it
and submit it:

```console
$ rsync -av my_calibration/ <user>@klone.hyak.uw.edu:/gscratch/<group>/<user>/runs/my_calibration/
$ ssh <user>@klone.hyak.uw.edu
$ cd /gscratch/<group>/<user>/runs/my_calibration
$ source env.sh && bash run.sh --dry-run
  java          /sw/openjdk/23.0.1/bin/java (Java 23)
  128 particles x 5 generations = 640 particles, 1920 ARCADE replicates
OK: the setup is runnable.
$ sbatch slurm_run.sh
$ cat arcade_outputs/run_status.txt
state: waiting
detail: iter_2: 128 simulations on 4 nodes x 32 CPUs (job 43790001); the next step (job 43790002) starts when they end
```

`slurm_run.sh` spreads each generation over the nodes of *Total CPUs at once*: on
4 nodes of 32 CPUs this calibration took 80 minutes from `sbatch` to the results,
about 5 minutes of simulations per generation, the rest mostly Slurm queue time
between the chained jobs. `sbatch slurm_one_node.sh` runs every generation in
one job on one node instead. When `run_status.txt` says
`state: finished`, the last step job's log (`slurm_logs/ded_step_<job>.out`) ends
with the comparison:

```text
  metric               target        median    wtd median
  doub_time              43.2        43.627        43.466
  colony_growth          28.4        28.893        28.714
  symmetry                0.9        0.8995         0.904
```

### Step 9 on your computer: choose a parameter set

Copy the three result files back:

```bash
rsync -av <user>@klone.hyak.uw.edu:/gscratch/<group>/<user>/runs/my_calibration/arcade_outputs/final_\* ./
```

`final_candidates.csv` lists one particle per particle-density maximum of the last
generation, densest first, with its parameters and its metrics:

| candidate | particles nearby | `SYNTHESIS_DURATION_MU` | `CELL_VOLUME_MU` | `MIGRATORY_THRESHOLD_MU` | `doub_time` | `colony_growth` | `symmetry` |
|---|---|---|---|---|---|---|---|
| generating value / target | | 637 | 2250 | 10 | 43.2 | 28.4 | 0.90 |
| **1** | 67 | 708 | 2420 | 12.1 | 43.6 | 30.8 | 0.91 |
| 2 | 49 | 610 | 2618 | 8.7 | 47.1 | 25.2 | 0.87 |
| 3 | 12 | 567 | 2111 | 14.4 | 43.3 | 28.0 | 0.89 |

Candidate 1 lies within 22 % of every generating value, and its metrics within
9 % of the targets (the seed-to-seed spread of `colony_growth` alone is about
8 %).
Candidate 3 matches the targets even more closely with `MIGRATORY_THRESHOLD_MU`
at 14.4, 44 % above the generating value: the metrics barely constrain it, which
is the equifinality the paper describes.
`final_summary.png` shows the weighted last generation: parameters on top (gray
dotted line: the template value, a reference only) and metrics below (red dashed
line: the target):

![final_summary.png of the worked example](docs/img/demo_final_summary.png)

`final_particles.csv` holds all 128 particles of the last generation with their
random-forest weights. The sampler omits the proposal-density correction, so the
weights are not calibrated posterior probabilities.

## Run on a Slurm cluster

![Data flow: the GUI exports a run directory, run.sh loops over generations on the cluster, the results are copied back](docs/img/ded_data_flow.png)

You copy the run directory to the cluster with your own `rsync`/`ssh` login;
every generation then runs there. The GUI has no network code. In short, on UW
Hyak:

```bash
# once: clone and install the package inside a short compute job
mkdir -p /gscratch/<group>/<user>/runs && cd /gscratch/<group>/<user> && git clone https://github.com/bagherilab/ded-pipeline.git
srun -A <group> -p compute -c 4 --mem=8G --time=01:00:00 --pty bash
# on the compute node (wait for its prompt):
module load conda openjdk/23.0.1
conda create -y -p $PWD/ded_env python=3.11 && conda activate $PWD/ded_env
python -m pip install -e ./ded-pipeline && python -c "import inverse_design"
python -m inverse_design.gui.pack_env && exit   # one file; jobs unpack it to local disk

# per calibration: copy from your computer (runs/ must already exist), then on the cluster
rsync -av ~/runs/my_calibration/ <user>@klone.hyak.uw.edu:/gscratch/<group>/<user>/runs/my_calibration/
cd /gscratch/<group>/<user>/runs/my_calibration
source env.sh && bash run.sh --dry-run    # ends with "OK: the setup is runnable."
sbatch slurm_run.sh                       # every generation, several nodes at a time
cat arcade_outputs/run_status.txt         # running / waiting / finished / stopped / failed
```

`slurm_one_node.sh` runs the whole calibration as one job on one node instead
(slower, but a single job). Both resume after a time limit or `scancel`.
Step-by-step commands, the Slurm fields, how the jobs chain, and how to tell
whether a run finished or failed: [docs/cluster.md](docs/cluster.md).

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

Development checks (as in CI): `poetry install --with dev --all-extras`, then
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
