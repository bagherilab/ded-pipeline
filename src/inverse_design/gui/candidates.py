"""Representative parameter sets of a finished run (``final_candidates.csv``).

The last generation usually holds several separated regions of parameter space that
all fit the targets (equifinality). Following the paper (Methods, Stage 3), the
particles are standardized, projected onto their first two principal components, and
a Gaussian KDE (Scott covariance factor, 100 x 100 grid, 5 x 5 maximum filter, 5%
relative-density threshold) locates the particle-density maxima. Each particle is
assigned to its nearest maximum.

For each maximum this module reports one real particle: the particle closest to the
maximum in the PC1-PC2 plane whose metrics were all computed. Candidate 1 sits at
the highest density maximum. (The paper instead re-simulated the parameter values
at each maximum, mapped back through the PCA; a real particle has simulated metrics
already.)
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from inverse_design.gui._lazy import LazyModule

pd = LazyModule("pandas")  # loaded on first use; --dry-run imports this module

FINAL_CANDIDATES_CSV = "final_candidates.csv"

THRESHOLD_RATIO = 0.05
NEIGHBORHOOD_SIZE = 5
RANDOM_STATE = 0

CANDIDATE_COLUMNS = ("candidate", "relative_density", "n_particles", "particle_fraction", "method")
METHOD_DENSITY = "density maximum"
METHOD_WEIGHT = "highest weight"


def find_candidates(
    particles: pd.DataFrame,
    parameter_labels: Sequence[str],
    metric_names: Sequence[str],
) -> pd.DataFrame:
    """One representative particle per density maximum, densest maximum first.

    ``particles`` are rows of ``final_particles.csv``. The result keeps every column
    of the chosen rows and prepends ``candidate`` (1 = highest density),
    ``relative_density`` (density at the maximum / the highest maximum's density),
    ``n_particles`` and ``particle_fraction`` (particles assigned to the maximum) and
    ``method``. When density maxima cannot be estimated (fewer than two perturbed
    parameters, or too few distinct particles for a 2D KDE), the result is the single
    highest-weight particle with complete metrics and ``method`` = "highest weight".
    """
    labels = list(parameter_labels)
    metrics = [m for m in metric_names if m in particles.columns]
    data = particles[labels].to_numpy(dtype=float)
    usable = np.isfinite(data).all(axis=1)
    complete = usable & particles[metrics].notna().all(axis=1).to_numpy()
    if not complete.any():
        return pd.DataFrame(columns=[*CANDIDATE_COLUMNS, *particles.columns])

    try:
        rows = _density_candidates(particles, data, usable, complete)
    except (ValueError, np.linalg.LinAlgError):
        rows = None
    if not rows:
        rows = [_weight_candidate(particles, complete)]
    out = pd.DataFrame(rows)
    return out[[*CANDIDATE_COLUMNS, *particles.columns]]


def _density_candidates(
    particles: pd.DataFrame, data: np.ndarray, usable: np.ndarray, complete: np.ndarray
) -> list[dict]:
    from scipy.stats import gaussian_kde

    from inverse_design.analyze.core.pca_peaks import perform_pca_and_find_peaks

    if data.shape[1] < 2:
        return []
    index = np.flatnonzero(usable)
    pca_result, peaks, *_ = perform_pca_and_find_peaks(
        data[index],
        n_components=2,
        threshold_ratio=THRESHOLD_RATIO,
        neighborhood_size=NEIGHBORHOOD_SIZE,
        random_state=RANDOM_STATE,
    )
    pcs = pca_result[:, :2]
    if len(peaks) == 0:
        return []
    density = gaussian_kde(pcs.T)(np.asarray(peaks).T)
    nearest_peak = np.argmin(np.linalg.norm(pcs[:, None, :] - peaks[None, :, :], axis=2), axis=1)
    rows = []
    for k in np.argsort(-density):
        distance = np.linalg.norm(pcs - peaks[k], axis=1)
        distance[~complete[index]] = np.inf
        if not np.isfinite(distance).any():
            continue
        row = particles.iloc[index[int(np.argmin(distance))]].to_dict()
        n_assigned = int((nearest_peak == k).sum())
        row.update(
            relative_density=float(density[k] / density.max()),
            n_particles=n_assigned,
            particle_fraction=n_assigned / len(index),
            method=METHOD_DENSITY,
        )
        rows.append(row)
    for i, row in enumerate(rows, start=1):
        row["candidate"] = i
    return rows


def _weight_candidate(particles: pd.DataFrame, complete: np.ndarray) -> dict:
    weights = particles["weight"].to_numpy(dtype=float)
    weights = np.where(complete & np.isfinite(weights), weights, -np.inf)
    row = particles.iloc[int(np.argmax(weights))].to_dict()
    row.update(
        candidate=1,
        relative_density=float("nan"),
        n_particles=int(complete.sum()),
        particle_fraction=1.0,
        method=METHOD_WEIGHT,
    )
    return row
