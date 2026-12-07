# Command-line pipeline

[Back to the README](../README.md)

The pipeline without the GUI: the SIR example and the ARCADE steps (input
generation, simulation, calibration) as the paper ran them. For a new ARCADE
calibration the [GUI](gui.md) is simpler.

## Path conventions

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

## SIR model

### SIR forward demo

Single SIR ABM run + S/I/R trajectory plot. No CLI args.

```bash
poetry run python -m inverse_design.models.sir.sir
```

**Expected output:**
- `sir_model.png` — S/I/R curves vs time (saved in CWD).
- stdout: peak infection day, final R count.

---

### Calibration on SIR

Recovers the four SIR parameters (`PI`, `PR`, `IIF`, `ISF`) from synthetic data generated at
known true values. No CLI args: the settings sit in the `__main__` block of
`src/inverse_design/rf/abc_smc_rf_sir.py` (true parameters, lattice size, `n_particles = 512`,
`n_iterations = 10`, `rf_type="DRF"`, `n_trees=50`, `n_processes=8`); edit them there.

```bash
poetry run python -m inverse_design.rf.abc_smc_rf_sir
```
Expected output (under `SIR_OUTPUT/n3_t365_l30/` in the current directory):
- `true_params.csv`, `target_values.csv`, `history.csv` — the synthetic observed data.
- `n512/iter_*/params.csv`, `n512/iter_*/statistics.csv` — particles and summary statistics per SMC iteration.
- stdout: per-iteration progress, posterior mean/std per parameter next to the true value, best particle.

---

## ARCADE

### Generate ARCADE input bundles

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

### Run ARCADE simulations

The examples use the JAR from [ARCADE JAR](../README.md#arcade-jar). ARCADE simulates
one input XML per call through the main class `arcade.core.ARCADE`; the JAR's default
entry point opens ARCADE's visualization window instead.

**Direct invocation (one input):**

```bash
ARCADE_JAR=$REPO/src/inverse_design/models/arcade-logging-necrotic.jar
mkdir -p $ARCADE_OUTPUT/run_default/inputs/input_1
java -Djava.awt.headless=true -cp "$ARCADE_JAR" arcade.core.ARCADE patch \
    $ARCADE_INPUTS/run_default/inputs/input_1.xml \
    $ARCADE_OUTPUT/run_default/inputs/input_1
# Optional heap: add -Xmx4096m after java, or set java_xmx / DED_JAVA_XMX below.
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
    # java_xmx='4096m',  # optional; or set DED_JAVA_XMX / run_spec.json java_xmx
)"
```
Expected output: one `$ARCADE_OUTPUT/run_default/inputs/input_<i>/` folder per input,
as above, and a `simulation_run.log` in the current directory (`DED_LOG_DIR=...`
moves it).

---

### Calibration on ARCADE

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
