# GUI: set up an ARCADE calibration

[Back to the README](../README.md)

A desktop GUI sets up a DED calibration from your own ARCADE XML template without
editing JSON or Python. The work has two stages:

| Stage | Tool | What it does | What you get |
|---|---|---|---|
| 1. Set up | GUI (`python -m inverse_design.gui`) | collects the ARCADE template, perturbed parameters, target metrics and DED hyperparameters | a run directory: `run_spec.json`, `template.xml`, the ARCADE JAR, `custom_metrics.py` and your analysis code (only with custom metrics), `run.sh`, `env.sh`, `slurm_run.sh`, `slurm_array.sh`, `slurm_one_node.sh`, `README.txt` |
| 2. Run | `run.sh` (the DED driver) | every generation: write ARCADE inputs → run ARCADE → compute metrics → random-forest weights → perturb into the next generation; resumes after an interruption | `arcade_outputs/final_particles.csv`, `final_candidates.csv` and `final_summary.png` |

The GUI does not run ARCADE itself: a calibration is thousands of simulations
(particles × generations × seeds), so stage 2 runs on a cluster; a personal
computer is too slow for a real calibration.

## Data flow

Paths below are relative to the exported run directory; `g` is the generation
(0 … G−1) and `i` the particle (1 … N).

![Data flow of a GUI run: set up on your computer, run.sh loops over generations on the cluster, results are copied back](img/ded_data_flow.png)

<sub>Source: `docs/img/ded_data_flow.svg`; re-render with `rsvg-convert -z 2 docs/img/ded_data_flow.svg -o docs/img/ded_data_flow.png`.</sub>

| Step | Reads | Writes |
|---|---|---|
| GUI export | your template, the JAR, `custom_metrics.py` and your analysis code (if any), the Slurm fields | `run_spec.json`, `template.xml`, a copy of the JAR, `custom_metrics.py` and your analysis code (only with custom metrics), `run.sh`, `env.sh`, `slurm_run.sh`, `slurm_array.sh`, `slurm_one_node.sh`, `README.txt`, `slurm_logs/` |
| Start of `run.sh` | `run_spec.json` | `arcade_outputs/run_spec_used.json`, `targets.json`, `param_columns.json`, `run_status.txt` (updated at every step until the run ends) |
| Sample generation `g` | `run_spec.json` (ranges); for `g ≥ 1` also the parameters and weights of generation `g−1` | `arcade_inputs/iter_g/parameter_log.csv`, `lineage.csv` (`g ≥ 1`) |
| Write inputs | `template.xml`, `parameter_log.csv` | `arcade_inputs/iter_g/inputs/input_i.xml` |
| Run ARCADE | `input_i.xml`, the JAR | `arcade_outputs/iter_g/inputs/input_i/` (CELLS and LOCATIONS snapshots per seed and time point); log in `arcade_outputs/simulation_run.log` |
| Metrics | the ARCADE outputs, `custom_metrics.py` (if any) | `arcade_outputs/iter_g/all_param_df.csv`, `final_metrics.csv` |
| Weights | `all_param_df.csv`, `final_metrics.csv`, `targets.json` | `arcade_outputs/iter_g/weights.csv`, `ess.json` |
| After the last generation | the last generation's tables and weights | `arcade_outputs/final_particles.csv`, `final_candidates.csv`, `final_summary.png` |

Every step first checks whether its output already exists, so re-running `run.sh`
after an interruption resumes where it stopped. On Slurm, `sbatch slurm_run.sh`
splits each generation: a step job does every step except *Run ARCADE* (as
`run.sh --prepare-only`), node jobs run ARCADE on several nodes at once, writing
to the same `arcade_outputs/iter_g/inputs/input_i/` folders, and the next step job
picks up from *Metrics*. Results stay on the cluster
until you copy `arcade_outputs/` (or only the three final files) back.

```bash
poetry install --all-extras                # includes PySide6 (Python < 3.15)
poetry run python -m inverse_design.gui
# or start with a template loaded, e.g. the one used in the paper:
poetry run python -m inverse_design.gui src/inverse_design/sample_inputs/sample_combined_v3.xml
```

**What you must fill in** (marked `*` in the GUI): the XML template, the ARCADE
JAR, at least one ticked parameter, at least one metric with its target, the run
directory and, to run on a Slurm cluster, the Slurm account. Everything else has a
working default and sits in a folded *(optional)* section (▸ with a one-line
summary; click it to unfold): the ARCADE simulation settings come from the template, the DED settings
default to the paper's ARCADE calibration (1024 particles, 5 generations). A
section with a problem unfolds itself and turns red. *File → Open run_spec.json…*
reloads an exported run directory to change it.

## Screen 1 — ARCADE template & parameters

![Screen 1: ARCADE template and parameters](img/gui_screen1.png)

Pick your XML template and the ARCADE JAR (file dialogs open at the repository
root; the left-hand list holds the repository, your home folder and the folders
you used last, one click each). The GUI lists, alphabetically, every numeric parameter
in the template (plain numbers and the MU/SIGMA or MIN/MAX fields of
`NORMAL(...)`/`UNIFORM(...)`). Tick the ones to perturb (a click anywhere in the
*Perturb* cell) and edit their uniform prior range in the white *Min*/*Max*
cells (default 0.5x-1.5x of the template value); unticked rows are grey and keep
the template value. In every table, white cells can be edited or ticked and grey
cells cannot. Click a column title to sort by it (again to reverse); hover a row
to see where the parameter is in the XML. The *ARCADE simulation settings* (seeds per particle,
duration, snapshot interval, radius, margin) are prefilled from `<series>` and
apply to every simulation: one particle is one parameter set, simulated once per
seed. Every particle stays inside the ranges, and perturbed `UNIFORM` fields
always keep `MIN <= MAX`. ARCADE rounds an odd radius or margin up by one, so the
GUI warns about odd values.

## Screen 2 — Target metrics

![Screen 2: target metrics](img/gui_screen2.png)

Tick built-in metrics (doubling time, colony growth, symmetry, ...) under the
*Fit* before *Median target* and/or the one before *SD target* (the SD across
seeds, `_std`); the target cell next to each tick turns white: enter the target
value there. For your own metrics,
unfold *Custom metrics* and click *New file with examples…*: it writes a
`custom_metrics.py` with three working examples (`final_living_cells`, which
wraps a function of your own, `final_diameter_mm`, `late_growth_mm_per_day`). The rules for a custom metric:

- every top-level function whose name does not start with `_` and that takes one
  argument is a metric; its name is the metric name (no clash with a built-in
  name, no `_std` suffix);
- the argument is one seed of one particle;
- it returns one number; the pipeline takes the median and SD across seeds;
- a seed that raises or returns NaN/inf is skipped; a particle that fails on
  every seed is dropped.

**Reuse your own analysis code.** If you already have code that reads ARCADE
output, call it from a metric with the raw file paths instead of learning a new
API: `seed.last_timestamp` (the final snapshot), `seed.timestamps` (all
snapshots), `seed.cells_file(t)` and `seed.locations_file(t)` (the CELLS.json and
LOCATIONS.json paths at snapshot `t`), and `seed.folder`. The metric only wraps
your function:

```python
from my_analysis import count_living_cells   # your own module

def final_living_cells(seed):
    return count_living_cells(seed.cells_file(seed.last_timestamp))
```

You can also paste your function into `custom_metrics.py` instead of importing
it; then start its name with `_` (as `_count_living_cells` in the template),
because a pasted function that takes one argument would count as a metric.

Add the module under *Analysis code* (*Add file…* for a `.py` file, *Add
folder…* for a package). Export copies it into the run directory next to
`custom_metrics.py`, so the import also works on the cluster without installing
anything there. A module in the same folder as the custom metrics file imports
without being added, but only modules added under *Analysis code* are copied.
Reload and *Test on sample output…* re-import them, so edits take effect.

Without existing code, use the parsed data: `seed.cells(t)` (list of cell dicts:
`"id"`, `"pop"`, `"state"`, `"volume"`, ...), `seed.locations(t)` (list of
location dicts: `"coordinate"`, `"ids"`) and `seed.days()` (snapshot times in
days).

*Test on sample output…* runs the functions on an existing ARCADE output folder
before you start a run. The targets in the screenshots are illustrative.

## Screen 3 — DED settings & export

![Screen 3: DED settings and export](img/gui_screen3.png)

Choose the run directory (*Browse…* on a folder that is not empty suggests a new
`<template>_<date>` folder inside it) and where it runs: *Slurm cluster* or *This
computer*. *This computer* hides the Slurm fields; the Slurm scripts are still
written, so the folder can go to a cluster later.

*Resources* holds *CPUs per node* (`n_cpu`: the ARCADE simulations one node job
runs at once, 32 on Hyak; on *This computer*, the simulations run at once), the
Java heap and, on Slurm, total CPUs, memory per CPU and time limits. *DED settings*
control the search, not a single simulation: particles per generation, number of
generations, random-forest settings (`n_trees`, `min_samples_leaf`) and
`random_state`. The defaults are the
paper's ARCADE calibration; fewer particles finish sooner but fit less closely
(the README's worked example uses 128 and finished in 80 minutes on 4 nodes). Choose a run directory and click *Export run directory*; *Dry run*
then checks the exported directory (Java, JAR, template, metrics) and shows the
plan.

*Copy the ARCADE JAR into the run directory* (under *Run directory contents*, on
by default) puts the JAR next to `run_spec.json` and stores a relative
`jar_path`, so the folder runs unchanged after you copy it to a cluster. The
*Slurm cluster* fields (account, partition, environment setup) and the Slurm
resources go into `env.sh` and the Slurm scripts. *Total CPUs at once* is how many CPUs a generation uses, in node
jobs of *CPUs per node* CPUs; the field shows the resulting number of nodes.
*Java heap per simulation (-Xmx)* (`java_xmx` in `run_spec.json`, also used on
your computer) caps each ARCADE process's heap; blank leaves the JVM default, a
quarter of the memory `java` sees, which on a Slurm node is often the whole job's
memory for every simulation at once. Large simulations (e.g. with vasculature) can
then exhaust the node job's memory together: set a heap below *Memory per CPU*,
e.g. `3g` with `4G`; export refuses a heap that is not below it. *Environment setup* is prefilled with the Hyak setup of
[docs/cluster.md](cluster.md): `module load openjdk/23.0.1` (ARCADE needs Java 21 or newer),
`command -v conda >/dev/null || module load conda` (Lmod refuses to load conda
when it is already active, and `sbatch` passes your shell's environment on) and
`conda activate /gscratch/<group>/<user>/ded_env`, with `<group>` taken from
*Account* and `<user>` from *Cluster folder* (your folder under
`/gscratch/<group>/`, not always your login name); it follows both until you
edit it. For *Account* `cheme` it is the lab's shared environment,
`conda activate /gscratch/cheme/chiu/ded_env`, whatever the folder: members of
`cheme` skip the install of [docs/cluster.md](cluster.md) step 1.
Without it, `env.sh` activates no Python and `run.sh` stops with
`python not found` and the fix.

## Run the exported directory on this computer

For a small test only. Activate the Python environment with this package
installed (Java 11+ on `PATH`):

```bash
bash run_dir/run.sh --dry-run        # check the setup and print the plan
bash run_dir/run.sh                  # run every generation; re-running resumes
```

With Poetry instead of an activated environment, run them from the repository
folder as `poetry run bash /path/to/run_dir/run.sh --dry-run`. Without an active
environment `run.sh` stops with `python: not found`.

Keep a test short but long enough for the colony to grow: with a duration of
one day `doub_time` is infinite for every particle, and the run stops with
`none of the ... simulations produced finite target metrics`, listing the
non-finite count of each target.

To run it on a Slurm cluster, see [cluster.md](cluster.md).
