# A discovery of emergent drivers (DED) uncovers parameter hierarchies in spatiotemporal agent-based tumor models

**Po-Hao Chiu¹, Jacob I. Evarts², Jason Y. Cain¹, Neda Bagheri¹⋅²**
¹ Department of Chemical Engineering, University of Washington, Seattle, WA 98195, USA
² Department of Biology, University of Washington, Seattle, WA 98195, USA

[![CI](https://github.com/bagherilab/inverse-design/actions/workflows/ci.yml/badge.svg)](https://github.com/bagherilab/inverse-design/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/)
[![Poetry](https://img.shields.io/badge/package-Poetry-60A5FA.svg)](https://python-poetry.org/)
[![Code style: Black](https://img.shields.io/badge/code%20style-Black-000000.svg)](https://github.com/psf/black)
[![Lint: Ruff](https://img.shields.io/badge/lint-Ruff-46A2F1.svg)](https://docs.astral.sh/ruff/)
[![Lint: Pylint](https://img.shields.io/badge/pylint-%E2%89%A58.0-yellowgreen.svg)](https://pylint.pycqa.org/)
[![Tests: Pytest](https://img.shields.io/badge/tests-pytest-0A9EDC.svg)](https://docs.pytest.org/)
[![Coverage](https://codecov.io/gh/bagherilab/inverse-design/graph/badge.svg)](https://codecov.io/gh/bagherilab/inverse-design)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.19963225.svg)](https://doi.org/10.5281/zenodo.19963225)

---

Approximate Bayesian Computation (ABC) for agent-based models. Estimates ABM parameters that drive desired emergent behaviors. Companion code for the paper.

## 0. What this project does

- **Inverse parameter estimation** for stochastic ABMs via rejection ABC and ABC-SMC with random forests (RF / DRF).
- **Forward models supported**: ARCADE (Java JAR cell agent simulator), SIR (Python ABM), BDM (birth-migration-death demo), Lotka-Volterra (benchmark).
- **Workflow**: prior → simulate → metric distance → posterior → analysis (MI, Sobol, redundancy) → publication figures.
- **Outputs**: posterior parameter distributions, sensitivity / mutual-information rankings, simplified models, paper figures.

## Table of contents

0. [What this project does](#0-what-this-project-does)
1. [Setup / Installation](#1-setup--installation)
2. [CLI: SIR models](#2-cli-sir-models)
3. [CLI: ARCADE input generation + simulation](#3-cli-arcade-input-generation--simulation)
4. [Reproduce the paper from the Zenodo data](#4-reproduce-the-paper-from-the-zenodo-data)
5. [Analysis modules](#5-analysis-modules)
6. [License](#6-license)
7. [Reference](#7-reference)

### Path conventions

Replace these placeholders with paths on your machine. No path is hard-coded.

| Placeholder | Meaning | Example |
|---|---|---|
| `$ARCADE_INPUTS` | Generated XML input bundles | `/data/arcade_inputs` |
| `$ARCADE_OUTPUT` | ARCADE simulation outputs | `/data/arcade_output` |
| `$RESULTS` | Figures + analysis artifacts | `./results` |
| `$REPO` | Repo root | `./inverse_design` |

Set once per shell:

```bash
export ARCADE_INPUTS=/path/to/arcade_inputs
export ARCADE_OUTPUT=/path/to/arcade_output
export RESULTS=$PWD/results
```

---

## 1. Setup / Installation

Repo uses **Poetry** (`.venv/` in project root, see `poetry.toml`). Java 17 or newer required for the ARCADE JAR.

```bash
git clone <repo-url> && cd inverse_design
poetry install --with dev
poetry shell
```

Sanity check:

```bash
poetry run python -c "import sys; print(sys.executable)"   # must point to .venv
poetry run pytest tests/ -v
```

Lint (matches CI):

```bash
poetry run black --check --line-length 100 src tests
poetry run ruff check src tests
poetry run pylint src/inverse_design --fail-under=8.0
```

### ARCADE JAR setup

The ARCADE JAR is **not bundled** in this repo (too large for git). It ships inside
v1.0 of the paper's Zenodo archive (<https://doi.org/10.5281/zenodo.19963226>) as
`models/arcade-logging-necrotic.jar`, the build used for every simulation in the paper:

```bash
cd $REPO
curl -L -o inverse_design_paper_v1.0.tar.gz \
    "https://zenodo.org/records/19963226/files/inverse_design_paper_v1.0.tar.gz?download=1"
tar -xzf inverse_design_paper_v1.0.tar.gz --strip-components=1 \
    -C src/inverse_design inverse_design_paper_v1.0/models/arcade-logging-necrotic.jar
```

This places it at `$REPO/src/inverse_design/models/arcade-logging-necrotic.jar`, the
path the examples below use. Verify Java and the JAR:

```bash
java -version   # need Java 17 or newer
java -Djava.awt.headless=true -cp $REPO/src/inverse_design/models/arcade-logging-necrotic.jar \
    arcade.core.ARCADE --help
```

ARCADE source: <https://github.com/bagherilab/ARCADE>.

---

## 2. CLI: SIR models

### 2.1 SIR forward demo

Single SIR ABM run + S/I/R trajectory plot. No CLI args.

```bash
poetry run python -m inverse_design.models.sir.sir
```

**Expected output:**
- `sir_model.png` — S/I/R curves vs time (saved in CWD).
- stdout: peak infection day, final R count.

---

### 2.2 ABC-SMC-RF inference on SIR

Hydra-driven. Configs live at `src/inverse_design/conf/`. Override any field on the CLI with `key=value`.

**Tunable hyperparameters** (override via Hydra `key=value`):

| Arg | Type | Default | Meaning |
|---|---|---|---|
| `abc.sobol_power` | int | 9 | `2^p` Sobol samples per iteration |
| `abc.epsilon` | float | 0.033 | Acceptance distance threshold |
| `abc.n_iterations` | int | 5–10 | SMC iterations |
| `abc.n_trees` | int | 50–500 | Trees per RF |
| `abc.min_samples_leaf` | int | 5 | Min leaf size |
| `abc.subsample_ratio` | float | 0.5 | Bootstrap subsample fraction |
| `abc.rf_type` | str | `DRF` | `RF` (regressor) or `DRF` (distributional) |
| `abc.criterion` | str | `CART` | RF split criterion |
| `abc.random_state` | int | 42 | Seed |
| `abc.parameter_ranges.<P>.{min,max}` | float | per-config | Override prior for parameter `P` |
| `abc.targets.<i>.{metric,value,weight}` | mixed | per-config | Override target metric `i` |

**Example — default run:**

```bash
poetry run python -m inverse_design.examples.example_with_model model=sir
```
Expected output:
- `$RESULTS/SIR/iter_*/all_param_df.csv` — accepted samples per SMC iteration.
- `$RESULTS/SIR/final_metrics.csv`, `final_parameters.csv`.
- stdout: per-iteration acceptance rate, distance threshold ε.

**Example — tighter tolerance + more trees:**

```bash
poetry run python -m inverse_design.examples.example_with_model \
    model=sir \
    abc.epsilon=0.01 \
    abc.n_trees=500 \
    abc.sobol_power=10
```
Expected output: same artifacts as above; finer posterior, ~5–10× longer runtime, narrower KDE in downstream figures.

**Example — override target infection peak:**

```bash
poetry run python -m inverse_design.examples.example_with_model \
    model=sir \
    abc.targets.0.value=0.4 \
    abc.targets.0.weight=2.0
```
Expected output: posterior shifts to parameter regimes producing 40% peak infection; weighted distance prioritizes that target.

---

## 3. CLI: ARCADE input generation + simulation

### 3.0 GUI quick start (recommended for new ARCADE users)

A desktop GUI sets up a DED calibration from your own ARCADE XML template without
editing JSON or Python. The work has two stages:

| Stage | Tool | What it does | What you get |
|---|---|---|---|
| 1. Set up | GUI (`python -m inverse_design.gui`) | collects the ARCADE template, perturbed parameters, target metrics and DED hyperparameters | a run directory: `run_spec.json`, `template.xml`, the ARCADE JAR, `custom_metrics.py`, `run.sh`, `env.sh`, `slurm_run.sh`, `slurm_array.sh`, `README.txt` |
| 2. Run | `run.sh` (the DED driver) | every generation: write ARCADE inputs → run ARCADE → compute metrics → random-forest weights → perturb into the next generation; resumes after an interruption | `arcade_outputs/final_particles.csv` and `arcade_outputs/final_summary.png` |

The GUI does not run ARCADE itself: a calibration is thousands of simulations
(particles × generations × seeds), so stage 2 runs on a cluster; a personal
computer is too slow for a real calibration.

#### Data flow

Paths below are relative to the exported run directory; `g` is the generation
(0 … G−1) and `i` the particle (1 … N).

![Data flow of a GUI run: set up on your computer, run.sh loops over generations on the cluster, results are copied back](docs/img/ded_data_flow.png)

<sub>Source: `docs/img/ded_data_flow.svg`; re-render with `rsvg-convert -z 2 docs/img/ded_data_flow.svg -o docs/img/ded_data_flow.png`.</sub>

| Step | Reads | Writes |
|---|---|---|
| GUI export | your template, the JAR, `custom_metrics.py`, the Slurm fields | `run_spec.json`, `template.xml`, a copy of the JAR, `custom_metrics.py`, `run.sh`, `env.sh`, `slurm_run.sh`, `slurm_array.sh`, `README.txt`, `slurm_logs/` |
| Start of `run.sh` | `run_spec.json` | `arcade_outputs/run_spec_used.json`, `targets.json`, `param_columns.json`, `run_status.txt` (updated at every step until the run ends) |
| Sample generation `g` | `run_spec.json` (ranges); for `g ≥ 1` also the parameters and weights of generation `g−1` | `arcade_inputs/iter_g/parameter_log.csv`, `lineage.csv` (`g ≥ 1`) |
| Write inputs | `template.xml`, `parameter_log.csv` | `arcade_inputs/iter_g/inputs/input_i.xml` |
| Run ARCADE | `input_i.xml`, the JAR | `arcade_outputs/iter_g/inputs/input_i/` (CELLS and LOCATIONS snapshots per seed and time point); log in `arcade_outputs/simulation_run.log` |
| Metrics | the ARCADE outputs, `custom_metrics.py` | `arcade_outputs/iter_g/all_param_df.csv`, `final_metrics.csv` |
| Weights | `all_param_df.csv`, `final_metrics.csv`, `targets.json` | `arcade_outputs/iter_g/weights.csv`, `ess.json` |
| After the last generation | the last generation's tables and weights | `arcade_outputs/final_particles.csv`, `final_summary.png` |

Every step first checks whether its output already exists, so re-running `run.sh`
after an interruption resumes where it stopped. With the Slurm array option,
`run.sh --prepare-only` does the steps before *Run ARCADE* and stops; the array
runs ARCADE, writing to the same `arcade_outputs/iter_g/inputs/input_i/` folders;
the next `--prepare-only` picks up from *Metrics*. Results stay on the cluster
until you copy `arcade_outputs/` (or only the two final files) back.

```bash
poetry install                             # includes PySide6 (Python < 3.15)
poetry run python -m inverse_design.gui
# or start with a template loaded, e.g. the one used in the paper:
poetry run python -m inverse_design.gui src/inverse_design/sample_inputs/sample_combined_v3.xml
```

#### Screen 1 — ARCADE template & parameters

![Screen 1: ARCADE template and parameters](docs/img/gui_screen1.png)

Pick your XML template and the ARCADE JAR. The GUI lists every numeric parameter
in the template (plain numbers and the MU/SIGMA or MIN/MAX fields of
`NORMAL(...)`/`UNIFORM(...)`). Tick the ones to perturb and edit their uniform
prior range (default 0.5x-1.5x of the template value); unticked parameters keep
the template value. The *ARCADE simulation settings* (seeds per particle,
duration, snapshot interval, radius, margin) are prefilled from `<series>` and
apply to every simulation: one particle is one parameter set, simulated once per
seed. Every particle stays inside the ranges, and perturbed `UNIFORM` fields
always keep `MIN <= MAX`. ARCADE rounds an odd radius or margin up by one, so the
GUI warns about odd values.

#### Screen 2 — Target metrics

![Screen 2: target metrics](docs/img/gui_screen2.png)

Tick built-in metrics (doubling time, colony growth, symmetry, ...) and enter one
target value each, for the median across seeds and/or the SD across seeds
(`_std`). For your own metrics, click *New from template…*: it writes a
`custom_metrics.py` with two working examples (`final_diameter_mm`,
`late_growth_mm_per_day`). The rules for a custom metric:

- every top-level function whose name does not start with `_` and that takes one
  argument is a metric; its name is the metric name (no clash with a built-in
  name, no `_std` suffix);
- the argument is one seed of one particle: `seed.timestamps`,
  `seed.last_timestamp`, `seed.days()`, `seed.cells(t)` (CELLS.json),
  `seed.locations(t)` (LOCATIONS.json);
- it returns one number; the pipeline takes the median and SD across seeds;
- a seed that raises or returns NaN/inf is skipped; a particle that fails on
  every seed is dropped.

*Test on sample output…* runs the functions on an existing ARCADE output folder
before you start a run. The targets in the screenshots are illustrative.

#### Screen 3 — DED settings & export

![Screen 3: DED settings and export](docs/img/gui_screen3.png)

These settings control the DED search, not a single simulation: particles per
generation, number of generations, random-forest settings (`n_trees`,
`min_samples_leaf`), `random_state`, and `n_cpu` (ARCADE simulations run in
parallel). Choose a run directory and click *Export run directory*; *Dry run*
then checks the exported directory (Java, JAR, template, metrics) and shows the
plan.

*Copy the ARCADE JAR into the run directory* (on by default) puts the JAR next to
`run_spec.json` and stores a relative `jar_path`, so the folder runs unchanged
after you copy it to a cluster. The optional *Slurm cluster* fields (account,
partition, time limits, memory per CPU, environment setup) go into `env.sh`,
`slurm_run.sh` and `slurm_array.sh`; leave them empty to edit those files on the
cluster instead.

#### Run the exported directory on this computer

For a small test only. Activate the Python environment with this package
installed (Java 17+ on `PATH`):

```bash
bash run_dir/run.sh --dry-run        # check the setup and print the plan
bash run_dir/run.sh                  # run every generation; re-running resumes
```

#### Run the exported directory on a Slurm cluster

The GUI only writes the run directory. Everything after that runs on the
cluster: the whole package is installed there, so every generation (metrics,
random-forest weights, the next generation's inputs) is computed on the cluster
and nothing returns to your computer until you copy the results back.

```
Your computer                              Cluster (your own account)
1. GUI exports the run directory
   (ranges, targets, template, JAR, scripts)
        |  2. you copy it (rsync over your ssh login)
        +--------------------------------> 3. sbatch slurm_run.sh
                                              run.sh loops over every generation:
                                              inputs -> ARCADE -> metrics
                                              -> RF weights -> next inputs -> ...
        +<-------------------------------- 4. two result files when done
5. you copy back final_particles.csv and final_summary.png
```

What the GUI and the scripts do and do not do:

- The GUI has no network code. It does not log in to the cluster, store a
  password, or upload anything; you move the files with your own `ssh`/`rsync`
  login (on Hyak with Duo), as for any other job.
- Data moves only between your computer and your cluster account, never through a
  third-party server.
- Every file that runs on the cluster is plain text you can read first: `run.sh`,
  `env.sh` (only the environment lines you entered), `slurm_run.sh`,
  `slurm_array.sh`. The only programs the package starts are `java` (ARCADE) and,
  read-only, `scontrol show config` (to find the cluster's `MaxArraySize`).
- It runs under your own Slurm account with your own permissions. The package is
  installed from GitHub and PyPI like any Python package.

The commands below use UW Hyak (`klone`);
replace `<user>`, `<group>` (your Slurm account, listed by `hyakalloc`) and the
`module load` line for another cluster. Every command was tested on Hyak.

**1. Install the package on the cluster (once).** Use a filesystem the compute
nodes can read (on Hyak `/gscratch`, not `/tmp`). Any Python >= 3.11 and
Java >= 17 work. Install inside a short compute job: on a Hyak login node the
same `pip install` takes hours on `/gscratch`, in a compute job about 2 minutes.

```bash
ssh <user>@klone.hyak.uw.edu
mkdir -p /gscratch/<group>/<user>/runs && cd /gscratch/<group>/<user>
git clone https://github.com/bagherilab/inverse-design.git
srun -A <group> -p compute -c 4 --mem=8G --time=01:00:00 --pty bash
module load conda coenv/jdk/17.0.8
conda create -y -p $PWD/ded_env python=3.11
conda activate $PWD/ded_env
pip install -e ./inverse-design
python -c "import inverse_design" && java -version
exit                                 # leave the compute job
```

On Hyak, use the `conda` module for Python: the `coenv/python` modules lack
`_ctypes`, so scipy fails to import in a venv built from them.

**2. Fill the Slurm fields before you export (optional).** On Screen 3, for
Hyak:

| Field | Example |
|---|---|
| Account | `<group>` |
| Partition | `compute` |
| Time limit, one job | `1-00:00:00` (a whole calibration; resubmit to continue) |
| Time limit, one array task | `04:00:00` (one ARCADE simulation) |
| Memory per CPU | `4G` |
| Environment setup | `module load conda coenv/jdk/17.0.8`<br>`conda activate /gscratch/<group>/<user>/ded_env` |

If you leave them empty, edit `env.sh` (the environment lines) and the
`##SBATCH --account` / `##SBATCH --partition` lines of `slurm_run.sh` and
`slurm_array.sh` on the cluster (remove one `#`).

**3. Copy the run directory to the cluster** (on your computer):

```bash
rsync -av ~/runs/my_calibration/ \
    <user>@klone.hyak.uw.edu:/gscratch/<group>/<user>/runs/my_calibration/
```

The parent folder (`runs/`, made in step 1) must already exist: the `rsync` that
ships with macOS does not create it and fails with `unexpected end of file`. The
folder holds the JAR, so nothing in `run_spec.json` needs editing. (If you
exported without the JAR copy, set `jar_path` in `run_spec.json` to the JAR's
path on the cluster.)

**4. Check the setup on the cluster:**

```bash
ssh <user>@klone.hyak.uw.edu
cd /gscratch/<group>/<user>/runs/my_calibration
source env.sh                        # loads Java and the Python environment
bash run.sh --dry-run                # prints the plan; ends with "OK: the setup is runnable."
```

**5. Submit.** Choose one mode; both resume from finished simulations.

- **A. One job for the whole calibration.** `run.sh` runs `n_cpu` ARCADE
  simulations at a time on one node and loops over every generation:

  ```bash
  sbatch slurm_run.sh                  # submit from inside the run directory
  squeue -u $USER                      # job state
  tail -f slurm_logs/ded_run_<jobid>.out
  ```

  If the job hits its time limit, run `sbatch slurm_run.sh` again; it continues
  where it stopped.

- **B. One Slurm array per generation.** Spreads each generation over many
  nodes (one array task = one simulation). Repeat until the last generation is
  done:

  ```bash
  source env.sh
  bash run.sh --prepare-only
  # writes generation g's ARCADE inputs and prints the line to submit, e.g.
  #   sbatch --array=1-1024 --chdir=/gscratch/.../my_calibration /gscratch/.../my_calibration/slurm_array.sh 0
  sbatch --array=1-1024 --chdir=/gscratch/<group>/<user>/runs/my_calibration \
      /gscratch/<group>/<user>/runs/my_calibration/slurm_array.sh 0
  squeue -u $USER                      # wait until the array has finished
  bash run.sh --prepare-only           # weights generation g, writes generation g+1
  ```

  After the last generation, `--prepare-only` writes the final results instead of
  a new generation. Slurm rejects array task ids at or above the cluster's
  `MaxArraySize` (1001 on Hyak; `scontrol show config | grep MaxArraySize`).
  `--prepare-only` reads it and then prints several `sbatch` lines whose last
  argument is an index offset; submit every printed line. `--prepare-only`
  computes the metrics of a whole generation, so for large runs start it in a
  short interactive job instead of on the login node:
  `srun -A <group> -p compute -c 4 --mem=16G --time=01:00:00 --pty bash`.

**6. Copy the results back** (on your computer):

```bash
rsync -av "<user>@klone.hyak.uw.edu:/gscratch/<group>/<user>/runs/my_calibration/arcade_outputs/final_*" \
    ~/runs/my_calibration/arcade_outputs/
# or every generation's tables (large: includes the ARCADE outputs):
# rsync -av <user>@klone.hyak.uw.edu:/gscratch/<group>/<user>/runs/my_calibration/arcade_outputs ~/runs/my_calibration/
```

**How to tell whether a run finished or failed**

`run.sh` keeps a three-line status file, overwritten at each step:

```bash
cat arcade_outputs/run_status.txt
# state: running
# detail: iter_1: running 1024 of 1024 ARCADE simulations (64 at a time)
# updated: 2026-11-30T14:05:12
```

`state` is one of `running`, `waiting` (mode B: inputs prepared, the array has
to run), `finished`, `stopped` (time limit or `scancel`; run it again to resume)
or `failed` (the reason is in `detail`). Only `run.sh` writes it, so in mode B it
reads `waiting` until your next `run.sh --prepare-only`. A run killed without
warning (node failure, `kill -9`) cannot update it and keeps saying `running`;
`squeue` then no longer lists the job.

| State | What you see |
|---|---|
| Running | `squeue -u $USER` lists the job; mode A's log grows: `tail -f slurm_logs/ded_run_<jobid>.out` |
| Finished | `run_status.txt` says `finished`; `arcade_outputs/final_particles.csv` and `final_summary.png` exist (they are written last); mode A's log ends with the summary table (ESS, each metric's target, median and weighted median) |
| Failed | `run_status.txt` says `failed: <reason>`; `sacct -j <jobid>` shows `FAILED`; the log ends with `error: ...` (an error in `env.sh` stops the job before `run.sh` starts, so only the log shows it). `java not found` or `inverse_design not importable` means `env.sh` needs fixing |
| Some simulations failed | not an error: the log warns `Simulation input_<i> did not finish` and those particles count as invalid; the run stops only when none of a generation's simulations is valid, pointing to `arcade_outputs/simulation_run.log` |
| Mode B, one task | `slurm_logs/ded_arcade_<jobid>_<task>.out` ends with `iter_<g>/input_<i>: done` (or `skipped` when it had already finished) |

DED itself sends no notification; Slurm can e-mail you when a job ends or fails
by adding `#SBATCH --mail-type=END,FAIL` and `#SBATCH --mail-user=<your e-mail>`
to `slurm_run.sh` (for an array, one e-mail arrives when the whole array ends).

#### Results

- `arcade_outputs/final_particles.csv`: the final generation, one row per
  particle with its parameter values, random-forest weight and target metrics.
- `arcade_outputs/final_summary.png`: weighted histograms of every perturbed
  parameter (over its prior range, template value marked) and of every target
  metric (target marked).
- Per generation: `iter_<g>/all_param_df.csv`, `final_metrics.csv`,
  `weights.csv`, `ess.json`, and the ARCADE outputs.

The final particle set carries random-forest weights. The sampler omits the
proposal-density correction, so the weights are not calibrated posterior
probabilities.

### 3.1 Generate ARCADE input bundles

Sobol-sampled parameter sets → ARCADE XML inputs.

**Args** (`inverse_design.examples.generate_combined_inputs`):

| Arg | Type | Default | Meaning |
|---|---|---|---|
| `--profile` | `generic`\|`s3-coculture` | `generic` | Parameter profile |
| `--template-path` | path | — | XML template |
| `--output-dir` | path | — | Where bundle lands |
| `--sobol-power` | int | 8 | `2^p` samples |
| `--source-mode` | `grid`\|`point` | `grid` | Source perturbation geometry |
| `--radius` | float | 8 | Tumor radius |
| `--margin` | float | 2 | Padding → `radius_bound` |
| `--hex-size` | float | 30 | Hex side scale |
| `--y-interval` | int | 4 | Y spacing for source sampling |
| `--seed` | int | 42 | Sobol seed |
| `--params` | list | (all) | Subset of parameters to perturb |
| `--params-file` | path | — | JSON parameter spec / range overrides |
| `--chain-based` | flag | off | Chain-based combined generation |
| `--lr-summary-json` | path | — | Required w/ `--chain-based` |
| `--peak-name` | str | — | Required w/ `--chain-based` |
| `--list-params` | flag | off | Print available params + exit |
| `--continuous-samples-per-discrete-combo` | int | — | s3-coculture only |

**Example — default 256 samples:**

```bash
poetry run python -m inverse_design.examples.generate_combined_inputs \
    --profile generic \
    --template-path $REPO/src/inverse_design/sample_inputs/sample_combined_v3.xml \
    --output-dir $ARCADE_INPUTS/run_default \
    --sobol-power 8
```
Expected output:
- `$ARCADE_INPUTS/run_default/inputs/input_1.xml` … `input_256.xml` — ARCADE input files.
- `$ARCADE_INPUTS/run_default/parameter_log.csv` — the sampled value of every parameter per input.
- `$ARCADE_INPUTS/run_default/parameter_ranges.csv` — the sampled range of every parameter.

**Example — high-resolution + parameter subset:**

```bash
poetry run python -m inverse_design.examples.generate_combined_inputs \
    --profile generic \
    --template-path $REPO/src/inverse_design/sample_inputs/sample_combined_v3.xml \
    --output-dir $ARCADE_INPUTS/run_high_res \
    --sobol-power 10 \
    --params CELL_VOLUME_MU AFFINITY GLUCOSE_UPTAKE_RATE_MU X_SPACING Y_SPACING \
    --seed 7
```
Expected output: 1024 inputs in `$ARCADE_INPUTS/run_high_res/inputs/`; only the listed
parameters vary and the rest keep their template values. With `--source-mode grid`
(the default), the list must include the source spacings `X_SPACING` and `Y_SPACING`.

---

### 3.2 Run ARCADE simulations

The examples use the JAR from [ARCADE JAR setup](#arcade-jar-setup). ARCADE simulates
one input XML per call through the main class `arcade.core.ARCADE`; the JAR's default
entry point opens ARCADE's visualization window instead.

**Direct invocation (one input):**

```bash
ARCADE_JAR=$REPO/src/inverse_design/models/arcade-logging-necrotic.jar
mkdir -p $ARCADE_OUTPUT/run_default/inputs/input_1
java -Djava.awt.headless=true -cp "$ARCADE_JAR" arcade.core.ARCADE patch \
    $ARCADE_INPUTS/run_default/inputs/input_1.xml \
    $ARCADE_OUTPUT/run_default/inputs/input_1
```
Expected output in `$ARCADE_OUTPUT/run_default/inputs/input_1/`:
- `combined_grid_<seed>_<tick>.CELLS.json` and `.LOCATIONS.json` for seeds
  `0000`–`0009`, every 720 ticks (12 h) up to tick 10080 (7 days).
- `combined_grid.json` — the simulation setup.

**Batch driver (Python, all inputs in parallel):**

```bash
poetry run python -c "
from inverse_design.examples.run_simulations import run_simulations
run_simulations(
    input_dir='$ARCADE_INPUTS/run_default/inputs',
    output_dir='$ARCADE_OUTPUT/run_default',
    jar_path='$REPO/src/inverse_design/models/arcade-logging-necrotic.jar',
    max_workers=4,
)"
```
Expected output: one `$ARCADE_OUTPUT/run_default/inputs/input_<i>/` folder per input,
as above, and a `simulation_run.log` in the current directory (`DED_LOG_DIR=...`
moves it).

---

### 3.3 ABC-SMC-RF inference on ARCADE

Main inference loop. JSON-config driven. Run it from `$REPO/src/inverse_design`: it
reads the ARCADE JAR at `models/arcade-logging-necrotic.jar` and resolves
`template_path` and the `base_*` paths against the working directory.

**Args** (`inverse_design.rf.arcade_example`):

| CLI arg | Type | Required | Meaning |
|---|---|---|---|
| `--config` | path | yes | JSON config (hyperparameters below) |
| `--target` | path | yes | JSON `{metric: value}` targets |

**Tunable hyperparameters** (in `--config` JSON):

| Key | Default | Meaning |
|---|---|---|
| `sobol_power` | 9 | `2^p` samples per iteration |
| `n_iterations` | 5 | SMC iterations |
| `rf_type` | `"DRF"` | `"RF"` or `"DRF"` |
| `n_trees` | 50 | Trees per forest |
| `min_samples_leaf` | 5 | Min leaf size |
| `subsample_ratio` | 0.5 | Bootstrap fraction |
| `criterion` | `"CART"` | RF split criterion |
| `random_state` | 42 | Seed |
| `n_particles` | null | Particles per generation; overrides `2^sobol_power` |
| `simplify_model` | `true` | Enable redundancy-based simplification; reads `<base_dir>/iter_4/all_param_df.csv` from an earlier run, so set `false` for a first run |
| `correlation_threshold` | 0.8 | LR redundancy cutoff |
| `n_group` | 3 | Grouping for parameter clustering |
| `n_min_sample` | 5 | Min accepted samples per iter |
| `radius` / `margin` / `hex_size` | 10 / 2 / 30 | Source geometry |
| `base_input_dir` | path | Where generated input XMLs go |
| `base_output_dir` | path | Where ARCADE writes |
| `base_dir` | path | Run-specific working dir |
| `run_name` | null | Names the run folder under `base_input_dir` / `base_output_dir`; derived from the settings when null |
| `base_s3_dir` | str/null | Optional S3 prefix for upload |

Required keys without a default: `template_path` (ARCADE XML template), `n_cpu`
(parallel simulations), `mean_only` (`true` perturbs only the mean of each
distributed parameter) and `peak_name` (e.g. `"Peak 1"`; used by `simplify_model`).

Like any DED run, these examples run thousands of ARCADE simulations; submit them
as cluster jobs. A personal computer is too slow (one 7-day, 10-seed simulation
takes several minutes on one core).

**Example — small test run** (4 particles × 2 generations × 10 seeds):

```bash
cd $REPO/src/inverse_design
poetry run python -m inverse_design.rf.arcade_example \
    --config ../../configs/examples/arcade_quick_test.json \
    --target ../../configs/target.json
```
`configs/target.json` holds the breast targets (`doub_time`, `symmetry`,
`colony_growth` and the SDs `doub_time_std`, `symmetry_std`). With
`"run_name": "quick_test"` the run writes (paths relative to `$REPO`):
- `data/arcade_inputs/quick_test/iter_k/inputs/input_<i>.xml` and
  `parameter_log.csv` — the ARCADE inputs of generation `k`.
- `data/arcade_output/quick_test/iter_k/inputs/input_<i>/` — ARCADE outputs.
- `data/arcade_output/quick_test/iter_k/all_param_df.csv`, `final_metrics.csv`,
  `weights.csv`, `ess.json` — parameters, metrics and random-forest weights of
  generation `k`; `lineage.csv` (in the inputs folder) links particles of
  generation `k ≥ 1` to their parents.
- `data/arcade_output/quick_test/targets.json` — the targets used.

**Example — the 1024-particle breast configuration:**
`configs/config_combined_n1024_iter5.json` (1024 particles, 5 generations, mean
parameters only, no simplification, 32 CPUs). Its `base_*` paths point at the
original cluster scratch space and S3 bucket; edit them (and set
`"base_s3_dir": null`) before running it the same way with
`--config ../../configs/config_combined_n1024_iter5.json`.

To change hyperparameters, copy a config and edit the keys in the table above.
Input XMLs are generated during the run; none are stored in the repo.

**On-disk layout** centralized in `inverse_design.io.ArcadeRunLayout` (`src/inverse_design/io/arcade_layout.py`).

---

## 4. Reproduce the paper from the Zenodo data

The particle sets, summary metrics, and analysis tables of the revised manuscript
are archived on Zenodo, version v1.2
([10.5281/zenodo.23031991](https://doi.org/10.5281/zenodo.23031991)). Everything
in this section reads that archive only. No ARCADE simulation runs, and each step
finishes in under a minute on a laptop. You need about 6 GB of free disk.

### 4.1 Download

The archive is about 1.1 GB, split into eleven parts. Download it into a new
workspace folder next to a clone of this repository:

```bash
mkdir ded_workspace && cd ded_workspace
git clone https://github.com/bagherilab/inverse-design inverse_design
(cd inverse_design && poetry install)

base=https://zenodo.org/records/23031991/files
for i in 00 01 02 03 04 05 06 07 08 09 10; do
    curl -L -o inverse_design_paper_v1.2.tar.gz.part$i \
        "$base/inverse_design_paper_v1.2.tar.gz.part$i?download=1"
done
curl -L -o SHA256SUMS.txt "$base/SHA256SUMS.txt?download=1"
grep part SHA256SUMS.txt | shasum -a 256 -c     # Linux: sha256sum -c; every line must say OK
cat inverse_design_paper_v1.2.tar.gz.part* > inverse_design_paper_v1.2.tar.gz
tar -xzf inverse_design_paper_v1.2.tar.gz       # -> inverse_design_paper_v1.2/

# S6 Fig also needs one file from the v1.0 archive (53 MB; the one the JAR comes from)
curl -L -o inverse_design_paper_v1.0.tar.gz \
    "https://zenodo.org/records/19963226/files/inverse_design_paper_v1.0.tar.gz?download=1"
```

If a part fails its checksum, download that part again with `curl -C - -L -o ...`,
which resumes the download where it stopped.

### 4.2 Lay out the workspace

The scripts expect the data at fixed paths: the SIR runs under
`inverse_design/results/SIR/`, the target-variant and glioblastoma calibrations in
`ARCADE_OUTPUT/` next to the repository, and the revision analyses in a
`manuscript/` folder holding `paper/plos_revision/`. Run this from `ded_workspace/`:

```bash
Z=inverse_design_paper_v1.2

# Fig 2: SIR calibration (unpacks to 2.9 GB)
mkdir -p inverse_design/results/SIR/with_history
unzip -q $Z/particles/sir/published_n3_t365_l30_with_history.zip -d inverse_design/results/SIR/with_history
ln -s with_history/n3_t365_l30 inverse_design/results/SIR/n3_t365_l30
cp $Z/particles/sir/target_values.csv $Z/particles/sir/true_params.csv inverse_design/results/SIR/n3_t365_l30/

# S5 Fig and S7 Fig: target-variant and glioblastoma calibrations
mkdir ARCADE_OUTPUT
for z in $Z/particles/arcade/target_variants/*.zip $Z/particles/arcade/glioblastoma/*.zip; do
    unzip -q "$z" -d ARCADE_OUTPUT
done

# Revision analyses
cp -r inverse_design/paper/plos_revision manuscript
cp -r $Z/analysis manuscript/analysis_outputs
A=manuscript/analysis_outputs/pm50_reduced_campaign/ARCADE_OUTPUT
mkdir -p $A
for z in $Z/particles/arcade/pm50/ABC_SMC_RF_N*_pm50.zip $Z/particles/arcade/pm50/ABC_SMC_RF_N*_rep*.zip \
         $Z/particles/arcade/pm50_reduced/*.zip; do
    unzip -q "$z" -d $A || true     # 7 reduced runs are empty by design (see below)
done
cp -r manuscript/reduction_provenance/. $A/
mkdir -p manuscript/body/extended_data manuscript/body/updated_figures/figures
cp $Z/source_data/S2_Data.csv manuscript/body/extended_data/dendrogram_param_status.csv
tar -xzf inverse_design_paper_v1.0.tar.gz -O \
    inverse_design_paper_v1.0/analysis_outputs/metric_err_pct.json > manuscript/body/metric_err_pct.json

# S13 Table: the N = 5000 run with its lineage maps
mkdir -p n5000_lineage n5000
unzip -q $Z/particles/arcade/pm50/ABC_SMC_RF_N5000_pm50_lineage.zip -d n5000_lineage
ln -s ../$A/abc_smc_rf_n5000_pm50 n5000/output
ln -s ../n5000_lineage/abc_smc_rf_n5000_pm50 n5000/input
ln -s ../manuscript/analysis_outputs/r216_peak_ancestry/g4_peak_assignments.csv n5000/
```

Seven pairwise-regression runs (P1–P4 at r = 0.9, and P4 at r = 0.8, 0.75, and 0.7)
have empty zips: no parameter pair reached the correlation threshold, so no reduced
calibration was run, and `unzip` reports `zipfile is empty` for them. The reduction
files these runs and the others need (`lr_predictions_r*_p*.json`) are not in the
Zenodo archive; they are in this repository under
`paper/plos_revision/reduction_provenance/`, and the `cp` line above puts them in place.

### 4.3 Figures from `scripts/`

Run from `ded_workspace/inverse_design/`:

| Item | Command | Output (under `results/figures/`) |
|---|---|---|
| Fig 2 | `poetry run python scripts/generate_sir_figure.py` | `SIR/SIR.png` |
| S5 Fig | `poetry run python scripts/combine_feasible_metrics_ranges.py` | `feasible/feasible_metrics_ranges_combined.png` |
| S7 Fig | `poetry run python scripts/generate_gliob_fit_figures.py` | `gliob/A_histograms.png` |
| S7 Fig (published histogram style) | `poetry run python scripts/generate_legacy_gliob_histograms.py --base-dir ../ARCADE_OUTPUT/ABC_SMC_RF_N1024_combined_grid_glioblastoma --output-dir results/figures/gliob_legacy` | `gliob_legacy/A_histograms.png` |

### 4.4 Revision analyses in `paper/plos_revision/`

Run from `ded_workspace/manuscript/`, with the repository's environment:

```bash
PY=$(cd ../inverse_design && poetry env info --executable)
```

| Item | Command | Check |
|---|---|---|
| Fig 3 P1–P4 assignments | `$PY analysis_scripts/freeze_pm50_canonical_assignments.py` | prints `canonical counts=310/315/162/237` |
| Fig 4, S10 Fig, S1 Data | `$PY analysis_scripts/regenerate_simplification_matched.py` | rewrites `analysis_outputs/pm50_reduced_campaign/simplification_metric_summary.csv` and `simplification_mi_rank_comparison.csv`, identical to the archived ones |
| S9 Fig | `$PY analysis_scripts/regenerate_pm50_s2_s9.py` | `body/extended_data/figures/simplified_model_example/simplified_model_example.png` |
| S4 Fig, ARCADE panel | `$PY analysis_scripts/arcade_generation_errors.py analysis_outputs/pm50_reduced_campaign/ARCADE_OUTPUT --output s4_arcade_errors.csv` | prints `all values match S4 Fig` |
| S4 Fig, SIR panel | `$PY analysis_scripts/regenerate_s3_empirical_stopping.py --sir-dir ../inverse_design/results/SIR/with_history/n3_t365_l30 --output s4_sir.png` | `s4_sir.png` |
| S6 Fig | `$PY analysis_scripts/reviewer_seed_precision.py` | `body/updated_figures/figures/reviewer_closeout/png/seed_subsampling_precision.png` |
| S11 Table | `$PY analysis_scripts/canonical_pm50_mi_k_stability.py` | rewrites `analysis_outputs/pm50_fig3/canonical_mi_k_stability.csv`, identical to the archived one |
| S13 Table | `$PY analysis_scripts/r214_lineage_geometry.py ../n5000 --out s13_lineage` | `s13_lineage/transition_geometry.csv`, identical to `analysis_outputs/r214_lineage_geometry/` |

The other items in the table of `paper/plos_revision/README.md` do not run from
the archive alone:
- Fig 3 simulates the P1–P4 parameter sets with ARCADE.
- S1–S3 Fig and S1/S3 Table rerun SIR calibrations.
- The S2, S6, S7, S10, and S12 Tables and the S8 and S11 Figs read run folders
  on the cluster (`DED_HPC_ROOT`) or run for hours.

Their numbers are in the archive's `source_data/` workbooks, one per figure or
table, and in `analysis/`.

The scripts in `scripts/` that are not listed above were written for the original
submission's data (Zenodo v1.0) and are kept for reference.

---

## 5. Analysis modules

| Module | Role |
|---|---|
| `analyze/parameter_importance.py` | KSG/Gaussian MI + ranking heatmaps |
| `analyze/sensitivity_analysis.py` | SALib Sobol + RF importance + MI |
| `analyze/simplify_model.py` | Posterior redundancy → reduced parameter set |
| `analyze/abc_analysis.py` | Errors vs samples / acceptance / #params |
| `analyze/mi_suggestions.py` | MI suitability diagnostics |
| `analyze/lr_predictor.py` | Linear correlation chains + validation |
| `analyze/abc_metrics_comparison.py` | Iteration / scenario comparison plots |
| `analyze/analyze_sir.py` | SIR sensitivity heatmaps + joint posteriors |

---

## 6. License

MIT. See `LICENSE`.

ARCADE simulator licensed separately — see [bagherilab/ARCADE](https://github.com/bagherilab/ARCADE).

---

## 7. Reference

### Citation

If you find our work useful in your research or if you use parts of this code please consider citing our paper:

Chiu, P.-H., Evarts, J.I., Cain, J.Y., Bagheri, N. *A discovery of emergent drivers (DED) uncovers parameter hierarchies in spatiotemporal agent-based tumor models.* (Manuscript). Zenodo: <https://doi.org/10.5281/zenodo.19963225>

```bibtex
@article{chiu2026ded,
  title   = {A discovery of emergent drivers (DED) uncovers parameter hierarchies in spatiotemporal agent-based tumor models},
  author  = {Chiu, Po-Hao and Evarts, Jacob I. and Cain, Jason Y. and Bagheri, Neda},
  year    = {2026},
  doi     = {10.5281/zenodo.19963225},
  url     = {https://doi.org/10.5281/zenodo.19963225},
  note    = {Department of Chemical Engineering and Department of Biology, University of Washington, Seattle, WA 98195, USA}
}
```

Companion repos:
- ARCADE: <https://github.com/bagherilab/ARCADE>
- BDM demo: <https://github.com/pohaoc2/birth-migration-death>

Method references:

[^1]: Beaumont, M. A., Zhang, W., Balding, D. J., & Rannala, B. (2009). Approximate Bayesian computation in population genetics. *Genetics*, 182(2), 257–270.
[^2]: Raynal, L., et al. (2019). ABC random forests for Bayesian parameter inference. *Bioinformatics*, 35(10), 1720–1728.
[^3]: Sisson, S. A., Fan, Y., & Beaumont, M. (2018). *Handbook of approximate Bayesian computation.* CRC Press.
[^4]: Saltelli, A., et al. (2010). Variance-based sensitivity analysis of model output. *Computer Physics Communications*, 181(2), 259–270.
[^5]: Kraskov, A., Stögbauer, H., & Grassberger, P. (2004). Estimating mutual information. *Phys. Rev. E*, 69(6), 066138.
