"""Tests for the representative parameter sets written after a GUI run."""

import numpy as np
import pandas as pd

from inverse_design.gui.candidates import (
    CANDIDATE_COLUMNS,
    METHOD_DENSITY,
    METHOD_WEIGHT,
    find_candidates,
)

LABELS = ["A", "B", "C"]
METRICS = ["growth"]


def particles_from(points: np.ndarray, weights=None) -> pd.DataFrame:
    n = len(points)
    df = pd.DataFrame(points, columns=LABELS)
    df.insert(0, "input_folder", [f"input_{i}" for i in range(1, n + 1)])
    df.insert(0, "generation", 4)
    df["weight"] = np.full(n, 1.0 / n) if weights is None else weights
    df["growth"] = np.arange(n, dtype=float)
    return df


def two_regions(n_big: int = 120, n_small: int = 40) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    big = rng.normal([0.0, 0.0, 0.0], 0.3, size=(n_big, 3))
    small = rng.normal([6.0, 6.0, 0.0], 0.3, size=(n_small, 3))
    return particles_from(np.vstack([big, small]))


def test_two_regions_give_two_candidates_densest_first():
    particles = two_regions()
    out = find_candidates(particles, LABELS, METRICS)
    assert list(out.columns[: len(CANDIDATE_COLUMNS)]) == list(CANDIDATE_COLUMNS)
    assert list(out["candidate"]) == [1, 2]
    assert (out["method"] == METHOD_DENSITY).all()
    assert out["relative_density"].iloc[0] == 1.0 > out["relative_density"].iloc[1]
    # Candidate 1 is a real particle from the larger region; candidate 2 from the other.
    assert out["A"].iloc[0] < 3.0 < out["A"].iloc[1]
    assert set(out["input_folder"]) <= set(particles["input_folder"])
    assert out["n_particles"].sum() == len(particles)
    assert np.isclose(out["particle_fraction"].sum(), 1.0)


def test_representative_has_every_metric():
    particles = two_regions()
    first = find_candidates(particles, LABELS, METRICS)["input_folder"].iloc[0]
    particles.loc[particles["input_folder"] == first, "growth"] = np.nan
    out = find_candidates(particles, LABELS, METRICS)
    assert out["input_folder"].iloc[0] != first
    assert out["growth"].notna().all()


def test_too_few_particles_fall_back_to_highest_weight():
    particles = particles_from(np.array([[0.1, 0.2, 0.3], [0.5, 0.4, 0.9]]), [0.35, 0.65])
    out = find_candidates(particles, LABELS, METRICS)
    assert len(out) == 1
    assert out["method"].iloc[0] == METHOD_WEIGHT
    assert out["input_folder"].iloc[0] == "input_2"


def test_one_parameter_falls_back_to_highest_weight():
    particles = two_regions()
    particles["weight"] = np.linspace(0.0, 1.0, len(particles))
    out = find_candidates(particles, ["A"], METRICS)
    assert out["method"].iloc[0] == METHOD_WEIGHT
    assert out["input_folder"].iloc[0] == particles["input_folder"].iloc[-1]


def test_no_complete_particle_gives_empty_table():
    particles = two_regions()
    particles["growth"] = np.nan
    out = find_candidates(particles, LABELS, METRICS)
    assert out.empty and "candidate" in out.columns
