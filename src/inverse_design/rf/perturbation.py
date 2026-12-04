"""The paper's ARCADE perturbation kernel, kept free of heavy imports.

``inverse_design.rf.arcade_example`` re-exports these names; the GUI's Slurm step jobs
import them from here so that a step does not load matplotlib, seaborn and networkx.
"""

import logging
import os

import numpy as np

_KERNEL_SCALE_LOGGED = set()


def _kernel_scale_factor(iteration, max_iterations):
    """Perturbation width for generation `iteration`.

    The published schedule is max(0.01, 0.1 * (1 - t / T)) with T the total
    generation count. Because T is also the loop bound, resuming a finished run
    at a larger T re-widens the kernel at the join. DED_KERNEL_SCHEDULE overrides
    the formula with an explicit comma-separated list indexed from t = 1, so a
    continuation can keep contracting. Iterations past the end of the list fall
    back to the formula, and an unset or empty variable reproduces the published
    behaviour exactly.
    """
    raw = os.environ.get("DED_KERNEL_SCHEDULE", "").strip()
    source = "published formula"
    value = max(0.01, 0.1 * (1 - iteration / max_iterations))
    if raw:
        for _sep in (";", ":", " "):
            raw = raw.replace(_sep, ",")
        schedule = [float(x) for x in raw.split(",") if x.strip()]
        if 1 <= iteration <= len(schedule):
            value = schedule[iteration - 1]
            source = "DED_KERNEL_SCHEDULE"
        else:
            source = "published formula (past end of DED_KERNEL_SCHEDULE)"
    if iteration not in _KERNEL_SCALE_LOGGED:
        _KERNEL_SCALE_LOGGED.add(iteration)
        logging.info(
            "iteration %d: perturbation scale_factor %.6g from %s",
            iteration,
            value,
            source,
        )
    return value


def perturbation_kernel(
    params, param_columns, param_ranges, iteration=1, max_iterations=5, seed=42, config_params=None
):
    perturbed_params = params.copy()
    scale_factor = _kernel_scale_factor(iteration, max_iterations)
    # Match the param_ranges with the parameter columns
    param_ranges = {col_name: param_ranges[col_name] for col_name in param_columns}
    if len(params) != len(param_ranges):
        raise ValueError(f"Expected {len(param_ranges)} parameters, got {len(params)}")
    if config_params["perturbed_config"] == "cellular":
        for i, (param_name, (min_val, max_val)) in enumerate(param_ranges.items()):
            param_index = param_columns.index(param_name)
            param_range = max_val - min_val
            scale = param_range * scale_factor
            perturbed_params[param_index] += np.random.normal(0, scale)
    elif config_params["perturbed_config"] == "source":
        for i, (param_name, (min_val, max_val)) in enumerate(param_ranges.items()):
            param_index = param_columns.index(param_name)
            if param_name in ["X_SPACING", "Y_SPACING"]:
                if config_params["point_based"] and param_name == "Y_SPACING":
                    original_y_spacing = int(perturbed_params[param_index].split(":")[0])
                    perturb_value = config_params["y_interval"] * np.random.randint(-2, 3)
                    final_y_spacing = original_y_spacing + perturb_value
                    perturbed_params[param_index] = f"{final_y_spacing}:{final_y_spacing + 1}"
                else:
                    if param_name == "X_SPACING":
                        x_spacing_value = float(
                            perturbed_params[param_index].split(":")[-1]
                        ) + np.random.randint(-4, 5)
                    else:
                        y_spacing_value = float(
                            perturbed_params[param_index].split(":")[-1]
                        ) + np.random.randint(-4, 5)
                        # swap x and y spacing if y spacing is smaller than x spacing
                        x_final = min(x_spacing_value, y_spacing_value)
                        y_final = max(x_spacing_value, y_spacing_value)
                        perturbed_params[param_index - 1] = "*:" + str(int(x_final))
                        perturbed_params[param_index] = "*:" + str(int(y_final))
            elif param_name in ["GLUCOSE_CONCENTRATION", "OXYGEN_CONCENTRATION"]:
                param_range = max_val - min_val
                scale = param_range * scale_factor
                perturbed_params[param_index] += np.random.normal(0, scale)
    elif config_params["perturbed_config"] == "combined":
        # First handle cellular parameters
        cellular_params = {
            k: v
            for k, v in param_ranges.items()
            if k not in ["X_SPACING", "Y_SPACING", "GLUCOSE_CONCENTRATION", "OXYGEN_CONCENTRATION"]
        }
        for i, (param_name, (min_val, max_val)) in enumerate(cellular_params.items()):
            param_index = param_columns.index(param_name)
            param_range = max_val - min_val
            scale = param_range * scale_factor
            perturbed_params[param_index] += np.random.normal(0, scale)

        # Then handle source parameters
        source_params = {
            k: v
            for k, v in param_ranges.items()
            if k in ["X_SPACING", "Y_SPACING", "GLUCOSE_CONCENTRATION", "OXYGEN_CONCENTRATION"]
        }
        for i, (param_name, (min_val, max_val)) in enumerate(source_params.items()):
            param_index = param_columns.index(param_name)
            if param_name in ["X_SPACING", "Y_SPACING"]:
                if config_params["point_based"] and param_name == "Y_SPACING":
                    original_y_spacing = int(perturbed_params[param_index].split(":")[0])
                    perturb_value = config_params["y_interval"] * np.random.randint(-2, 3)
                    final_y_spacing = original_y_spacing + perturb_value
                    perturbed_params[param_index] = f"{final_y_spacing}:{final_y_spacing + 1}"
                else:
                    if param_name == "X_SPACING":
                        x_spacing_value = float(
                            perturbed_params[param_index].split(":")[-1]
                        ) + np.random.randint(-4, 5)
                    else:
                        y_spacing_value = float(
                            perturbed_params[param_index].split(":")[-1]
                        ) + np.random.randint(-4, 5)
                        # swap x and y spacing if y spacing is smaller than x spacing
                        x_final = min(x_spacing_value, y_spacing_value)
                        y_final = max(x_spacing_value, y_spacing_value)
                        perturbed_params[param_index - 1] = "*:" + str(int(x_final))
                        perturbed_params[param_index] = "*:" + str(int(y_final))
            elif param_name in ["GLUCOSE_CONCENTRATION", "OXYGEN_CONCENTRATION"]:
                param_range = max_val - min_val
                scale = param_range * scale_factor
                # print(f"scale: {scale}")
                # print(f"perturbed_params[param_index]: {perturbed_params[param_index]}")
                perturbed_params[param_index] += np.random.normal(0, scale)
    return perturbed_params
