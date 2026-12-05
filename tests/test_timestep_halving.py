import numpy as np

from gasbox.simulation import Simulation


def test_pressure_unchanged_at_half_dt(small_cfg):
    results = []
    for factor in (1, 0.5):
        small_cfg.integrator.dt = 1.0e-6 * factor
        sim = Simulation(small_cfg)                          # same seed: same starting gas
        sim.run()
        results.append(sim.pressure_meter.result())
    (P1, e1), (P2, e2) = results
    assert abs(P1 - P2) < 3 * np.hypot(e1, e2)


def test_collision_rate_unchanged_at_half_dt(collision_cfg):
    collision_cfg.run.t_end = 1.0e-4
    counts = []
    for factor in (1, 0.5):
        collision_cfg.integrator.dt = 5.0e-8 * factor
        sim = Simulation(collision_cfg)
        sim.run()
        counts.append(sim.n_collisions)
    c1, c2 = counts
    assert abs(c1 - c2) < 3 * np.sqrt(c1 + c2)             # counting (Poisson) error
