# Run a GUI run directory on a Slurm cluster

[Back to the README](../README.md) · [GUI guide](gui.md)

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
        +<-------------------------------- 4. three result files when done
5. you copy back final_particles.csv, final_candidates.csv and final_summary.png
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
Java >= 11 work (Hyak's module is Java 17, as in the paper's runs). Install inside
a short compute job: on a Hyak login node the same `pip install` takes hours on
`/gscratch`; in a compute job `conda create` takes about 7 minutes and
`pip install` about 2. A plain `pip install` gets only what a run needs; the GUI,
paper-analysis and S3 packages are extras (`gui`, `analysis`, `s3`), for example
`pip install -e './ded-pipeline[analysis]'`.

```bash
ssh <user>@klone.hyak.uw.edu
mkdir -p /gscratch/<group>/<user>/runs && cd /gscratch/<group>/<user>
git clone https://github.com/bagherilab/ded-pipeline.git
srun -A <group> -p compute -c 4 --mem=8G --time=01:00:00 --pty bash
# wait for the compute node's prompt, then paste the rest
module load conda coenv/jdk/17.0.8
conda create -y -p $PWD/ded_env python=3.11
conda activate $PWD/ded_env
python -m pip install -e ./ded-pipeline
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
| Cluster folder | `<user>`: your folder under `/gscratch/<group>/` (where `ded_env` is) |
| Partition | `compute` |
| Time limit, one job | `1-00:00:00` (a whole calibration; resubmit to continue) |
| Time limit, one array task | `04:00:00` (one ARCADE simulation) |
| Memory per CPU | `4G` |
| Environment setup | `module load coenv/jdk/17.0.8`<br>`command -v conda >/dev/null \|\| module load conda`<br>`conda activate /gscratch/<group>/<user>/ded_env` (prefilled from Account and Cluster folder) |

Environment setup is prefilled for the Hyak layout of step 1; check that the path
is where you created `ded_env`. The GUI warns while it is empty or still holds
`<group>`/`<user>`. If you leave a field empty, edit `env.sh` (the environment lines) and the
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

On a Hyak login node the dry run takes about 2 minutes, most of it importing
Python packages from `/gscratch`.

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
  # writes generation g's ARCADE inputs and prints the sbatch line(s) to submit;
  # copy them exactly. For 512 simulations:
  sbatch --array=1-512 --chdir=/gscratch/<group>/<user>/runs/my_calibration \
      /gscratch/<group>/<user>/runs/my_calibration/slurm_array.sh 0
  squeue -u $USER                      # wait until the array has finished
  bash run.sh --prepare-only           # weights generation g, writes generation g+1
  ```

  After the last generation, `--prepare-only` writes the final results instead of
  a new generation. A plain `sbatch slurm_array.sh` does not work: each line
  needs its `--array` list and generation number. Slurm rejects array task ids
  at or above the cluster's `MaxArraySize` (1001 on Hyak;
  `scontrol show config | grep MaxArraySize`). `--prepare-only` reads it and
  splits larger generations into several lines; the last argument is an index
  offset (simulated index = task id + offset). For 1024 simulations on Hyak it
  prints:

  ```bash
  sbatch --array=1-1000 --chdir=<run dir> <run dir>/slurm_array.sh 0
  sbatch --array=0-23 --chdir=<run dir> <run dir>/slurm_array.sh 0 1001
  ```

  Submit every printed line. `--prepare-only`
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
| Finished | `run_status.txt` says `finished`; `arcade_outputs/final_particles.csv`, `final_candidates.csv` and `final_summary.png` exist (they are written last); mode A's log ends with the summary table (ESS, each metric's target, median and weighted median) and candidate 1's metrics |
| Failed | `run_status.txt` says `failed: <reason>`; `sacct -j <jobid>` shows `FAILED`; the log ends with `error: ...` (an error in `env.sh` stops the job before `run.sh` starts, so only the log shows it). `java not found`, `python not found` or `inverse_design not importable` means `env.sh` needs fixing; `Lmod has detected the following error: Conda is already active` means `env.sh` runs `module load conda` unguarded (use `command -v conda >/dev/null \|\| module load conda`) |
| Some simulations failed | not an error: the log warns `Simulation input_<i> did not finish` and those particles count as invalid; the run stops only when none of a generation's simulations is valid, pointing to `arcade_outputs/simulation_run.log` |
| Mode B, one task | `slurm_logs/ded_arcade_<jobid>_<task>.out` ends with `iter_<g>/input_<i>: done` (or `skipped` when it had already finished) |

DED itself sends no notification; Slurm can e-mail you when a job ends or fails
by adding `#SBATCH --mail-type=END,FAIL` and `#SBATCH --mail-user=<your e-mail>`
to `slurm_run.sh` (for an array, one e-mail arrives when the whole array ends).

## Results

- `arcade_outputs/final_particles.csv`: the final generation, one row per
  particle with its parameter values, random-forest weight and target metrics.
- `arcade_outputs/final_candidates.csv`: the parameter sets to use. The last
  generation usually holds several separate regions of parameter space that all
  fit the targets (equifinality), so a single weighted mean or median can fall
  between them and fit none. As in the paper (Methods, Stage 3), `run.sh`
  standardizes the particles, projects them onto their first two principal
  components and locates the particle-density maxima with a Gaussian KDE (Scott
  covariance factor, 100 × 100 grid, 5 × 5 maximum filter, 5% relative-density
  threshold). Each row is the particle closest to one maximum, with its
  parameters, weight and metrics; `n_particles` counts the particles nearest to
  that maximum and `relative_density` compares its density with the highest.
  Candidate 1, at the highest density, is the default choice; the other rows are
  alternative parameter sets that fit about as well. (The paper re-simulated the
  parameter values at each maximum; the file reports real particles, whose metrics
  were already simulated.) With fewer than two perturbed parameters or too few
  particles for a 2D KDE, the file holds the highest-weight particle instead
  (`method` = `highest weight`).
- `arcade_outputs/final_summary.png`: weighted histograms of every perturbed
  parameter (over its prior range, template value marked) and of every target
  metric (target marked).
- Per generation: `iter_<g>/all_param_df.csv`, `final_metrics.csv`,
  `weights.csv`, `ess.json`, and the ARCADE outputs.

The final particle set carries random-forest weights. The sampler omits the
proposal-density correction, so the weights are not calibrated posterior
probabilities.
