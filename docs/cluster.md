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
                                              per generation: ARCADE on several
                                              nodes at once -> metrics -> RF weights
                                              -> next inputs -> ... (jobs chain)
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
  `slurm_array.sh`, `slurm_one_node.sh`. The only programs the package starts are
  `java` (ARCADE) and `sbatch` (each step of a multi-node run submits the next jobs).
- It runs under your own Slurm account with your own permissions. The package is
  installed from GitHub and PyPI like any Python package.

The commands below use UW Hyak (`klone`);
replace `<user>`, `<group>` (your Slurm account, listed by `hyakalloc`) and the
`module load` line for another cluster. Every command was tested on Hyak.

**1. Install the package on the cluster (once).** Members of the Hyak account
`cheme` skip this step: the lab's shared environment, `/gscratch/cheme/chiu/ded_env`
(installed and packed as below), is what the GUI fills in for Account `cheme`;
steps 2 to 6 are the same for everyone. Everyone else: use a filesystem the compute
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
module load conda openjdk/23.0.1
conda create -y -p $PWD/ded_env python=3.11
conda activate $PWD/ded_env
python -m pip install -e ./ded-pipeline
python -c "import inverse_design" && java -version
python -m inverse_design.gui.pack_env  # writes ded_env.tar.zst (5-25 minutes, see below)
exit                                 # leave the compute job
```

`pack_env` packs the environment into one file, `ded_env.tar.zst` (about 200 MB),
next to `ded_env`. Every Slurm job of a run directory then unpacks it once per node
to the node's local disk and runs Python from there: on Hyak, importing
scikit-learn, scipy and pandas from `/gscratch` takes 2–3 minutes per job, from
local disk about 3 seconds (plus about 10 seconds to unpack). Packing reads every
file of the environment once, so it takes 5–25 minutes depending on how busy
`/gscratch` is. Run it again after you install or upgrade packages; the dry run
reports a pack that is older than the environment. `git pull` in `ded-pipeline`
needs no new pack (the editable install reads the code from the clone). Without the
file, jobs use `ded_env` directly, only slower.

On Hyak, use the `conda` module for Python: the `coenv/python` modules lack
`_ctypes`, so scipy fails to import in a venv built from them.

**2. Fill the Slurm fields before you export.** On Screen 3, keep *Run on: Slurm
cluster* and, for Hyak, fill *Slurm cluster* (and unfold *Resources* to change
its defaults):

| Field | Example |
|---|---|
| CPUs per node (Resources) | `32`: the CPUs one node job uses (Hyak's `compute` nodes have 40 cores; 32 is known to work) |
| Account | `<group>` |
| Cluster folder | `<user>`: your folder under `/gscratch/<group>/` (where `ded_env` is; not used for `cheme`) |
| Partition | `compute` |
| Total CPUs at once | `128`: how many CPUs one generation uses, in nodes of *CPUs per node* (128 = 4 nodes x 32). `hyakalloc` shows your account's free CPUs; asking for more than are free makes the jobs wait in the queue |
| Time limit, one node job | `08:00:00`: one node's share of a generation, and each step between generations |
| Time limit, one-node run | `1-00:00:00`: the whole calibration with `slurm_one_node.sh` |
| Memory per CPU | `4G` |
| Environment setup | `module load openjdk/23.0.1`<br>`command -v conda >/dev/null \|\| module load conda`<br>`conda activate /gscratch/<group>/<user>/ded_env` (prefilled from Account and Cluster folder; for Account `cheme`, the shared `/gscratch/cheme/chiu/ded_env`) |

Environment setup is prefilled for the Hyak layout of step 1; check that the path
is where you created `ded_env`. The GUI warns while it is empty or still holds
`<group>`/`<user>`. If you leave a field empty, edit `env.sh` (the environment lines) and the
`##SBATCH --account` / `##SBATCH --partition` lines of `slurm_run.sh`,
`slurm_array.sh` and `slurm_one_node.sh` on the cluster (remove one `#`).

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

On a Hyak login node the dry run takes about 15 seconds. It also prints how many
nodes each generation uses.

**5. Submit.**

```bash
sbatch slurm_run.sh                  # submit from inside the run directory
squeue -u $USER                      # ded_step, then ded_node (one per node), then ded_step ...
cat arcade_outputs/run_status.txt    # what the run is doing now
```

`slurm_run.sh` is a short *step* job on 4 CPUs. It computes the random-forest
weights of the generation that just finished, writes the next generation's ARCADE
inputs, and submits them as one Slurm array of node jobs (`slurm_array.sh`, *CPUs
per node* CPUs each, up to *Total CPUs at once* in all). Each node job runs its
share of the simulations and then computes their metrics on its own CPUs
(`iter_<g>/node_metrics/`), so the step only reads them. The step also submits the next
step job, which waits for the array (`--dependency=afterany`). The chain runs
every generation without further input; after the last generation the step job
writes the final results and submits nothing. Each generation's split of
simulations over nodes is in `arcade_outputs/iter_<g>/node_plan.json`.

A simulation that fails is run again by the next round of node jobs; after three
rounds the chain stops with `state: failed` and points to the logs. If the chain
stops for any reason (time limit, `scancel`, a failed generation), run
`sbatch slurm_run.sh` again: finished simulations and generations are skipped.

To run the whole calibration as one job on one node instead (slower, but a single
job): `sbatch slurm_one_node.sh`. Both resume from finished simulations, so you can
switch between them.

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
# detail: iter_1: 1024 simulations on 4 nodes x 32 CPUs (job 43790001); the next step (job 43790002) starts when they end
# updated: 2026-11-30T14:05:12
```

`state` is one of `running` (a step job, or `slurm_one_node.sh`, is working),
`waiting` (the node jobs of a generation are queued or running; `detail` names
them and the next step job), `finished`, `stopped` (time limit or `scancel`;
submit again to resume) or `failed` (the reason is in `detail`). A run killed without
warning (node failure, `kill -9`) cannot update it and keeps saying `running`;
`squeue` then no longer lists the job.

| State | What you see |
|---|---|
| Running | `squeue -u $USER` lists `ded_step` or `ded_node` jobs (`ded_run` with `slurm_one_node.sh`); each step writes `slurm_logs/ded_step_<jobid>.out` |
| Finished | `run_status.txt` says `finished`; `arcade_outputs/final_particles.csv`, `final_candidates.csv` and `final_summary.png` exist (they are written last); the last `slurm_logs/ded_step_<jobid>.out` ends with the summary table (ESS, each metric's target, median and weighted median) and candidate 1's metrics |
| Failed | `run_status.txt` says `failed: <reason>`; `sacct -j <jobid>` shows `FAILED`; the log ends with `error: ...` (an error in `env.sh` stops the job before `run.sh` starts, so only the log shows it). `java not found`, `python not found` or `inverse_design not importable` means `env.sh` needs fixing; `Lmod has detected the following error: Conda is already active` means `env.sh` runs `module load conda` unguarded (use `command -v conda >/dev/null \|\| module load conda`) |
| Some simulations failed | not an error: the log warns `Simulation input_<i> did not finish` and those particles count as invalid; the run stops only when none of a generation's simulations is valid, pointing to `arcade_outputs/simulation_run.log` |
| One node job | `slurm_logs/ded_node_<jobid>_<node>.out` ends with `iter_<g> node <k>: <n> simulations run` |

DED itself sends no notification; Slurm can e-mail you when a job ends or fails
by adding `#SBATCH --mail-type=END,FAIL` and `#SBATCH --mail-user=<your e-mail>`
to `slurm_run.sh` (every step job then e-mails; for the last one only, check
`run_status.txt`).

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
  parameter (over its prior range; gray dotted line: the template value, a
  reference only) and of every target metric (red dashed line: the target).
- Per generation: `iter_<g>/all_param_df.csv`, `final_metrics.csv`,
  `weights.csv`, `ess.json`, and the ARCADE outputs.

The final particle set carries random-forest weights. The sampler omits the
proposal-density correction, so the weights are not calibrated posterior
probabilities.
