# Reproduce the paper from the Zenodo data

[Back to the README](../README.md)

The particle sets, summary metrics, and analysis tables of the revised manuscript
are archived on Zenodo, version v1.2
([10.5281/zenodo.23031991](https://doi.org/10.5281/zenodo.23031991)). Everything
in this section reads that archive only. No ARCADE simulation runs, and each step
finishes in under a minute on a laptop. You need about 6 GB of free disk.

## 1. Download

The archive is about 1.1 GB, split into eleven parts. Download it into a new
workspace folder next to a clone of this repository:

```bash
mkdir ded_workspace && cd ded_workspace
git clone https://github.com/bagherilab/ded-pipeline inverse_design
(cd inverse_design && poetry install --all-extras)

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

## 2. Lay out the workspace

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

## 3. Figures from `scripts/`

Run from `ded_workspace/inverse_design/`:

| Item | Command | Output (under `results/figures/`) |
|---|---|---|
| Fig 2 | `poetry run python scripts/generate_sir_figure.py` | `SIR/SIR.png` |
| S5 Fig | `poetry run python scripts/combine_feasible_metrics_ranges.py` | `feasible/feasible_metrics_ranges_combined.png` |
| S7 Fig | `poetry run python scripts/generate_gliob_fit_figures.py` | `gliob/A_histograms.png` |
| S7 Fig (published histogram style) | `poetry run python scripts/generate_legacy_gliob_histograms.py --base-dir ../ARCADE_OUTPUT/ABC_SMC_RF_N1024_combined_grid_glioblastoma --output-dir results/figures/gliob_legacy` | `gliob_legacy/A_histograms.png` |

## 4. Revision analyses in `paper/plos_revision/`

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
