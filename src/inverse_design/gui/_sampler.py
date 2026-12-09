"""The sampler of ``python -m inverse_design.gui.run``: ABCSMCRF driven by a RunSpec.

Kept apart from :mod:`inverse_design.gui._runner_core` so that importing the runner (for
``--dry-run``) does not load scikit-learn and scipy. Helpers are called as ``core.<name>``
so that tests replacing them on ``_runner_core`` reach the sampler.
"""

from __future__ import annotations

import functools
import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from inverse_design.gui import _runner_core as core
from inverse_design.gui._runner_core import GuiRunLayout
from inverse_design.gui.spec import RunSpec
from inverse_design.rf.abc_smc_rf_arcade import ABCSMCRF

logger = logging.getLogger("inverse_design.gui._runner_core")


class GuiABCSMCRF(ABCSMCRF):
    """ABCSMCRF with parameters/metrics from a :class:`RunSpec` instead of the paper's lists.

    Overrides only the model-specific steps; see the module docstring.
    """

    def __init__(
        self,
        spec: RunSpec,
        layout: GuiRunLayout,
        *,
        prepare_only: bool = False,
        n_cpu: Optional[int] = None,
    ):
        from inverse_design.rf.perturbation import perturbation_kernel

        hp = spec.hyperparameters
        param_ranges = {p.label: (float(p.min), float(p.max)) for p in spec.parameters}
        template = spec.resolve(spec.template_path)
        self.order_constraints = core.order.template_order_constraints(spec.parameters, template)
        super().__init__(
            n_iterations=hp.n_generations,
            sobol_power=core.sobol_power_for(hp.n_particles),
            n_particles=hp.n_particles,
            rf_type=hp.rf_type,
            n_trees=hp.n_trees,
            min_samples_leaf=hp.min_samples_leaf,
            param_ranges=param_ranges,
            random_state=hp.random_state,
            criterion=hp.criterion,  # type: ignore[arg-type]
            subsample_ratio=hp.subsample_ratio,
            n_cpu=n_cpu or hp.n_cpu,
            perturbation_kernel=perturbation_kernel,
            prior_pdf=functools.partial(core.box_prior_pdf, constraints=self.order_constraints),
            config_params=dict(core.KERNEL_CONFIG),
        )
        # The parent filters the paper's source-site names out of param_list; GUI labels
        # are plain columns, so keep every selected parameter.
        self.source_param_list = []
        self.param_list = list(param_ranges)
        self.spec = spec
        self.layout = layout
        self.template = template
        self.custom_file = spec.resolve(spec.custom_metrics_file)
        self.builtin_metrics, self.custom_metrics = core.metric_requests(spec.metrics)
        self.prepare_only = prepare_only
        self.sobol_seed = hp.random_state

    # -- input writing -----------------------------------------------------------------

    def _write_inputs(self, g: int, values: np.ndarray) -> None:
        core.write_generation_inputs(
            self.template, self.layout, g, values, self.spec.parameters, self.spec.simulation
        )

    def _first_iteration(
        self, input_dir: str, output_dir: str, jar_path: str, timestamps: list[str]
    ) -> None:
        """Generation 0: Sobol draw over the prior box (same helper as the paper)."""
        g = self.current_iteration
        dir_postfix = f"iter_{g}"
        if core.generation_is_analysed(str(self.layout.iter_out(g))):
            logger.info("Skipping input generation for %s: already analysed", dir_postfix)
        elif core.inputs_complete(self.layout, g, self.n_samples):
            logger.info("Inputs for %s already exist; reusing them", dir_postfix)
        else:
            values = core.constrained_sobol(
                self.param_ranges,
                self.param_list,
                self.sobol_power,
                self.sobol_seed,
                self.order_constraints,
            )
            self._write_inputs(g, values)
        self._run_parallel_simulations(
            str(self.layout.iter_in(g)), str(self.layout.iter_out(g)), jar_path
        )

        # --- From here on identical to ABCSMCRF._first_iteration. ---
        statistics, valid_parameters = self._analyze_simulation_results(
            input_dir, output_dir, dir_postfix, timestamps
        )
        target_stats_array = np.array(
            [statistics[target_name] for target_name in self.target_names]
        ).T
        target_stats_array, valid_parameters, kept = self._remove_invalid_rows(
            target_stats_array, valid_parameters
        )
        self.particle_ids.append([self._pending_particle_ids[i] for i in kept])
        target_stats, self.scaler = self.normalize_statistics(target_stats_array)
        self.target_values = self.scaler.transform(
            np.array(self.target_values).reshape(-1, len(self.target_values))
        ).flatten()
        self.parameter_samples.append(np.array(valid_parameters))
        self.parameter_columns = list(valid_parameters.columns)
        self.statistics.append(target_stats)

    def _subsequent_iteration(
        self, input_dir: str, output_dir: str, jar_path: str, timestamps: list[str]
    ) -> None:
        """Generations >= 1: weighted resampling + paper kernel, rejecting outside the box
        and any UNIFORM pair with MIN > MAX.

        The draw loop is ABCSMCRF._subsequent_iteration's (same RNG calls in the same
        order), minus the paper's source-site special cases; only input writing differs.
        """
        prev_parameters = self.parameter_samples[-1]
        prev_weights = self.weights[-1]

        n_candidates = self.n_samples
        parameters = np.zeros((n_candidates, prev_parameters.shape[1]), dtype=float)
        parent_positions: list[int] = []
        updated_param_ranges = {
            name: bounds
            for name, bounds in self.param_ranges.items()
            if name in self.parameter_columns
        }
        max_attempts = 10_000 * n_candidates
        attempts = 0

        i = 0
        while i < n_candidates:
            idx = self.rng.choice(len(prev_parameters), p=prev_weights)
            theta_star = prev_parameters[idx]
            theta_candidate = self.perturbation_kernel(
                params=theta_star,
                param_columns=self.parameter_columns,
                param_ranges=self.param_ranges,
                iteration=self.current_iteration,
                max_iterations=self.n_iterations,
                config_params=self.config_params,
            )
            prior_density = self.prior_pdf(
                theta_candidate,
                self.parameter_columns,
                param_ranges=updated_param_ranges,
                config_params=self.config_params,
            )
            if prior_density > 0:
                parameters[i] = theta_candidate
                parent_positions.append(int(idx))
                i += 1
            attempts += 1
            if attempts > max_attempts:
                raise RuntimeError(
                    f"Generation {self.current_iteration}: only {i} of {n_candidates} "
                    f"proposals fell inside the parameter ranges after {attempts} attempts."
                )

        g = self.current_iteration
        dir_postfix = f"iter_{g}"
        iter_in = self.layout.iter_in(g)
        already_analysed = core.generation_is_analysed(str(self.layout.iter_out(g)))
        inputs_pre_existed = already_analysed or core.inputs_complete(self.layout, g, n_candidates)
        if already_analysed:
            logger.info("Skipping input generation for %s: already analysed", dir_postfix)
        elif inputs_pre_existed:
            logger.info("Inputs for %s already exist; reusing them", dir_postfix)
        else:
            self._write_inputs(g, parameters)
        prev_ids = self.particle_ids[-1] if self.particle_ids else []
        core.write_lineage(
            str(iter_in),
            child_ids=list(range(1, n_candidates + 1)),
            parent_ids=[prev_ids[p] if p < len(prev_ids) else -1 for p in parent_positions],
            inputs_pre_existed=inputs_pre_existed,
        )
        self._run_parallel_simulations(str(iter_in), str(self.layout.iter_out(g)), jar_path)

        # --- From here on identical to ABCSMCRF._subsequent_iteration. ---
        statistics, valid_parameters = self._analyze_simulation_results(
            input_dir, output_dir, dir_postfix, timestamps
        )
        target_stats = np.array([statistics[target_name] for target_name in self.target_names]).T
        target_stats, valid_parameters, kept = self._remove_invalid_rows(
            target_stats, valid_parameters
        )
        self.particle_ids.append([self._pending_particle_ids[i] for i in kept])
        target_stats = self.scaler.transform(target_stats)
        if len(valid_parameters) < n_candidates:
            logger.warning(
                "Only %d valid simulations out of %d attempts", len(valid_parameters), n_candidates
            )
        self.parameter_samples.append(np.array(valid_parameters))
        self.statistics.append(target_stats)

    # -- simulations ---------------------------------------------------------------------

    def _run_parallel_simulations(self, input_dir: str, output_dir: str, jar_path: str) -> None:
        """Run the generation's missing simulations (same skip/prune rules as the parent)."""
        g = self.current_iteration
        if core.generation_is_analysed(output_dir):
            return
        core.prune_incomplete_outputs(output_dir, input_dir)
        missing = [
            i for i in range(1, self.n_samples + 1) if not self.layout.sim_dir(g, i).is_dir()
        ]
        if not missing:
            logger.info("iter_%d: all %d simulations already exist", g, self.n_samples)
            return
        if self.prepare_only:
            raise core.PrepareOnlyStop(g, self.layout.iter_in(g), len(missing), missing)
        logger.info(
            "iter_%d: running %d of %d ARCADE simulations with %d workers",
            g,
            len(missing),
            self.n_samples,
            self.n_cpu,
        )
        core.write_status(
            self.layout,
            "running",
            f"iter_{g}: running {len(missing)} of {self.n_samples} ARCADE simulations "
            f"({self.n_cpu} at a time)",
        )
        core.simulate_particles(
            Path(input_dir) / "inputs",
            Path(output_dir),
            Path(jar_path),
            missing,
            self.n_cpu,
            java_xmx=self.spec.java_xmx,
        )

    # -- metrics and parameters ------------------------------------------------------------

    def _analyze_simulation_results(
        self, input_dir: str, output_dir: str, dir_postfix: str, timestamps: list[str]
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Build (or reuse) ``final_metrics.csv`` and ``all_param_df.csv`` for a generation."""
        g = int(dir_postfix.split("_")[-1])
        final_metrics = self.layout.final_metrics(g)
        all_param = self.layout.all_param_df(g)
        if not final_metrics.exists():
            self._write_generation_tables(g)
        statistics = pd.read_csv(final_metrics)
        valid_parameters = pd.read_csv(all_param)
        if list(statistics[core.INPUT_FOLDER]) != list(valid_parameters[core.INPUT_FOLDER]):
            raise RuntimeError(f"{final_metrics} and {all_param} list different particles.")
        self._pending_particle_ids = core.particle_ids_from_folders(
            valid_parameters[core.INPUT_FOLDER]
        )
        statistics = statistics.drop(columns=[core.INPUT_FOLDER])
        valid_parameters = valid_parameters[self.param_list]
        return statistics, valid_parameters

    def _write_generation_tables(self, g: int) -> None:
        n = self.n_samples
        core.write_status(self.layout, "running", f"iter_{g}: computing metrics of {n} particles")
        names = [f"input_{i}" for i in range(1, n + 1)]
        log = pd.read_csv(self.layout.parameter_log(g))
        metrics = core.compute_metrics_table(
            [self.layout.sim_dir(g, i) for i in range(1, n + 1)],
            [self.layout.input_xml(g, i) for i in range(1, n + 1)],
            self.builtin_metrics,
            self.custom_file,
            self.custom_metrics,
            self.target_names,
            self.n_cpu,
        )
        stats = metrics[list(self.target_names)].to_numpy(dtype=float)
        n_valid = int(np.isfinite(stats).all(axis=1).sum())
        if n_valid == 0:
            bad = (~np.isfinite(stats)).sum(axis=0)
            counts = ", ".join(f"{name} {int(k)}/{n}" for name, k in zip(self.target_names, bad))
            raise RuntimeError(
                f"iter_{g}: none of the {n} simulations produced finite target metrics "
                f"(non-finite values per target: {counts}; a simulation that did not "
                "finish counts for every target). doub_time is inf when the colony does not "
                "grow, e.g. in a very short simulation. "
                f"Check {self.layout.output_root / 'simulation_run.log'} and the ARCADE "
                f"outputs under {self.layout.iter_out(g) / 'inputs'}."
            )
        if n_valid < n:
            logger.warning("iter_%d: %d of %d particles have finite metrics", g, n_valid, n)
        params = log[self.param_list].copy()
        params[core.INPUT_FOLDER] = names
        # all_param_df first: final_metrics.csv marks the generation as analysed.
        core.write_csv_atomic(params, self.layout.all_param_df(g))
        core.write_csv_atomic(metrics, self.layout.final_metrics(g))
        logger.info("iter_%d: wrote %s", g, self.layout.final_metrics(g))
