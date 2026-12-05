import numpy as np
import pytest
from scipy import stats
 
from gasbox.constants import K_B
from gasbox.initialise import (maxwell_boltzmann_velocities, monoenergetic_velocities,
                               place_positions, remove_drift)
from utils import N2_MASS
 
BOX = np.array([0.1, 0.1, 0.1])
 
 
def test_no_overlaps_and_inside_box(rng):
    r = np.full(300, 2e-3)
    pos = place_positions(300, BOX, r, rng)
    assert np.all(pos >= r[:, None]) and np.all(pos <= BOX - r[:, None])
    dist = np.linalg.norm(pos[:, None, :] - pos[None, :, :], axis=2)
    np.fill_diagonal(dist, np.inf)
    assert dist.min() >= 2 * r[0]
 
 
def test_impossible_box_raises(rng):
    with pytest.raises(ValueError):
        place_positions(1, BOX, 0.06, rng)               # diameter 0.12 m > box
 
 
def test_remove_drift_gives_zero_momentum(rng):
    mass = np.full(1000, N2_MASS)
    v = remove_drift(maxwell_boltzmann_velocities(1000, mass, 300.0, rng), mass)
    total = np.sum(mass[:, None] * v, axis=0)
    assert np.allclose(total, 0.0, atol=1e-35)
 
 
def test_temperature_matches_input(rng):
    n, T = 20000, 300.0
    mass = np.full(n, N2_MASS)
    v = remove_drift(maxwell_boltzmann_velocities(n, mass, T, rng), mass)
    T_measured = np.sum(mass * np.sum(v**2, axis=1)) / (3 * (n - 1) * K_B)
    sigma = T * np.sqrt(2 / (3 * n))                     # expected random spread of T
    assert abs(T_measured - T) < 3 * sigma
 
 
def test_speeds_follow_maxwell_boltzmann(rng):
    n, T = 20000, 300.0
    speeds = np.linalg.norm(maxwell_boltzmann_velocities(n, N2_MASS, T, rng), axis=1)
    edges = np.linspace(0, 1500, 31)
    counts, _ = np.histogram(speeds, bins=edges)
    # exact expected count per bin: N x (CDF at right edge - CDF at left edge)
    a = np.sqrt(K_B * T / N2_MASS)
    expected = n * np.diff(stats.maxwell.cdf(edges, scale=a))
    keep = expected >= 5                                  # chi^2 needs >= 5 expected per bin
    expected = expected[keep] * counts[keep].sum() / expected[keep].sum()
    assert stats.chisquare(counts[keep], expected).pvalue > 0.01
 
 
def test_monoenergetic_all_same_speed(rng):
    v = monoenergetic_velocities(5000, 493.0, rng)
    assert np.allclose(np.linalg.norm(v, axis=1), 493.0)
    assert np.linalg.norm(v.mean(axis=0)) < 3 * 493.0 / np.sqrt(5000)